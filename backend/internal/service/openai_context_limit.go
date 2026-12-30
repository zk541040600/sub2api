package service

import (
	"bytes"
	"container/list"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
	"time"

	"github.com/Wei-Shaw/sub2api/internal/pkg/logger"
	"github.com/Wei-Shaw/sub2api/internal/pkg/openai"
	coderws "github.com/coder/websocket"
	"github.com/gin-gonic/gin"
	"github.com/tidwall/gjson"
	"go.uber.org/zap"
)

// OpenAIContextLimitError 表示本地准入拒绝；调用方不能把它计入上游账号故障。
type OpenAIContextLimitError struct {
	Code    string // 客户端错误码：context_length_exceeded 或 context_usage_unavailable。
	Message string // 不含请求正文的具体拒绝原因。
}

func (e *OpenAIContextLimitError) Error() string { return e.Message }

// IsOpenAIContextLimitError 同时识别 HTTP 包装错误和 WebSocket 关闭错误。
func IsOpenAIContextLimitError(err error) bool {
	var refusal *OpenAIContextLimitError
	return errors.As(err, &refusal)
}

type openAIContextUsageKey struct {
	apiKeyID   int64  // Sub2API 客户端密钥 ID，隔离不同调用方的响应引用。
	responseID string // 上游生成的响应 ID。
}

type openAIContextUsageEntry struct {
	key       openAIContextUsageKey // 缓存所属调用方和响应。
	tokens    int                   // 该响应作为后续历史引用时的输入与输出 token 总量，包含缓存输入。
	expiresAt time.Time             // 参考用量失效时间；过期或进程重启后将历史标记为未计量。
}

// openAIContextUsageCache 只保存数字，不保存提示词；最多 4096 条，一小时失效。
// entries 的键为调用方和响应 ID，值指向 order 中的 openAIContextUsageEntry。
// order 按写入时间排列，所有读写均由 mu 保护。
type openAIContextUsageCache struct {
	mu      sync.Mutex
	entries map[openAIContextUsageKey]*list.Element
	order   list.List
}

// get 返回未过期用量；命中过期项时顺手删除，避免只读路径继续保留失效条目。
func (cache *openAIContextUsageCache) get(key openAIContextUsageKey, now time.Time) (int, bool) {
	cache.mu.Lock()
	defer cache.mu.Unlock()
	element := cache.entries[key]
	if element == nil {
		return 0, false
	}
	entry := element.Value.(openAIContextUsageEntry)
	if !now.Before(entry.expiresAt) {
		delete(cache.entries, key)
		cache.order.Remove(element)
		return 0, false
	}
	return entry.tokens, true
}

// rememberOpenAIContextUsage 只记录成功响应的数字用量；同一响应重写时刷新过期时间，
// 超过 4096 条时淘汰最早写入项。
func (s *OpenAIGatewayService) rememberOpenAIContextUsage(apiKeyID int64, result *OpenAIForwardResult) {
	if result == nil || result.Usage.InputTokens <= 0 {
		return
	}
	responseID := strings.TrimSpace(result.ResponseID)
	// 原生 WS 的 RequestID 就是 response.id；HTTP 的普通 x-request-id 不是 response.id，
	// 只有 resp_ 前缀才可作为回退，避免缓存不可引用的请求标识。
	if responseID == "" && strings.HasPrefix(result.RequestID, "resp_") {
		responseID = result.RequestID
	}
	if responseID == "" {
		return
	}
	cache := &s.openaiContextUsage
	cache.mu.Lock()
	defer cache.mu.Unlock()
	if cache.entries == nil {
		cache.entries = make(map[openAIContextUsageKey]*list.Element)
	}
	key := openAIContextUsageKey{apiKeyID: apiKeyID, responseID: responseID}
	if old := cache.entries[key]; old != nil {
		cache.order.Remove(old)
	}
	entry := openAIContextUsageEntry{key: key, tokens: result.Usage.InputTokens + result.Usage.OutputTokens, expiresAt: time.Now().Add(time.Hour)}
	cache.entries[key] = cache.order.PushBack(entry)
	for len(cache.entries) > 4096 {
		oldest := cache.order.Front()
		delete(cache.entries, oldest.Value.(openAIContextUsageEntry).key)
		cache.order.Remove(oldest)
	}
}

// openAIContextTokenLimit 返回模型对应的本地输入上限；先规范化别名拼写，
// 再接受日期和推理强度后缀，未知模型返回 0（不限制）。
func (s *OpenAIGatewayService) openAIContextTokenLimit(model string) int {
	if s == nil || s.cfg == nil {
		return 0
	}
	model = openai.CanonicalizeOpenAIModelAliasSpelling(model)
	switch {
	case model == "gpt-6.1-sol" || strings.HasPrefix(model, "gpt-6.1-sol-"):
		return s.cfg.Gateway.OpenAISolInputTokenLimit
	case model == "gpt-6-astra" || strings.HasPrefix(model, "gpt-6-astra-") || model == "gpt-6":
		return s.cfg.Gateway.OpenAIAstraInputTokenLimit
	default:
		return 0
	}
}

// checkOpenAIContextLimit 优先依据上游精确计数；不可用时按可见输入的本地估算执行限额。
// JSON 歧义仍按 context_usage_unavailable 拒绝，避免计数层与转发层选择不同字段。
// 图片、密文和不可读取的历史不按正文分词，只记为未计量项，不单独触发拒绝。
func (s *OpenAIGatewayService) checkOpenAIContextLimit(c *gin.Context, body []byte, model string, account *Account) error {
	if s == nil || s.cfg == nil || (s.cfg.Gateway.OpenAISolInputTokenLimit <= 0 && s.cfg.Gateway.OpenAIAstraInputTokenLimit <= 0) {
		return nil
	}
	if err := s.checkOpenAIContextJSON(body); err != nil {
		return err
	}
	limit := s.openAIContextTokenLimit(model)
	var request map[string]json.RawMessage
	if err := json.Unmarshal(body, &request); err != nil {
		// 模型未配置本地限额时，非对象 JSON 交回原生解析器报错，不在这里改成计数不可用。
		if limit <= 0 {
			return nil
		}
		return &OpenAIContextLimitError{Code: "context_usage_unavailable", Message: "Cannot count context: invalid JSON request."}
	}
	for field, raw := range request {
		if !strings.EqualFold(field, "model") {
			continue
		}
		var wireModel string
		_ = json.Unmarshal(raw, &wireModel)
		if wireLimit := s.openAIContextTokenLimit(wireModel); wireLimit > 0 && (limit <= 0 || wireLimit < limit) {
			limit = wireLimit
		}
	}
	if limit <= 0 {
		return nil
	}

	// 压缩用于恢复超长会话，不先要求原上下文通过生成限额。
	if isOpenAIResponsesCompactPath(c) || isOpenAIContextCompaction(request) {
		return nil
	}

	// 官方端点按模型输入计量媒体、加密项及历史引用；不以传输字符串长度或本地回退值冒充。
	count, countErr := s.countOpenAIContextAtUpstream(c, account, request, model)
	if countErr == nil {
		if count > limit {
			// 精确计数的拒绝也保留来源和阈值，便于区分本地策略与真正的上游生成错误。
			logger.L().Info(fmt.Sprintf("[%s] checkOpenAIContextLimit input context rejected", "OpenAI"),
				zap.Int64("api_key_id", getAPIKeyIDFromContext(c)), zap.String("model", model),
				zap.String("source", "upstream_exact"), zap.Int("input_tokens", count), zap.Int("limit", limit), zap.Bool("rejected", true))
			return &OpenAIContextLimitError{Code: "context_length_exceeded", Message: fmt.Sprintf("Upstream input context for %s is %d tokens; the local limit is %d. Compact the conversation or reduce the input.", model, count, limit)}
		}
		return nil
	}

	return s.checkOpenAILocalContextLimit(c, request, model, limit, countErr.Error(), false)
}

// isOpenAIContextCompaction 只识别原生流式压缩标记，普通正文中的压缩指令仍须检查限额。
func isOpenAIContextCompaction(request map[string]json.RawMessage) bool {
	if !gjson.ParseBytes(request["stream"]).Bool() {
		return false
	}
	for _, item := range gjson.ParseBytes(request["input"]).Array() {
		if item.Get("type").String() == "compaction_trigger" {
			return true
		}
	}
	return false
}

// checkOpenAILocalContextLimit 供 HTTP 回退和独立写入历史的 WS 路径共用，只按本轮可见输入执行限额。
// historyUnavailable 表示本帧会话历史无法读取；已缓存的历史 usage 只写入诊断，不加入阈值比较。
func (s *OpenAIGatewayService) checkOpenAILocalContextLimit(c *gin.Context, request map[string]json.RawMessage, model string, limit int, reason string, historyUnavailable bool) error {
	if limit <= 0 || isOpenAIContextCompaction(request) {
		return nil
	}
	estimate, estimateErr := estimateOpenAIContext(request, model)
	estimate.HistoryUnavailable = estimate.HistoryUnavailable || historyUnavailable
	if estimateErr != nil {
		// 分词失败时没有可信的可见输入数，记录固定原因并交给实际生成链路校验，不在这里拒绝。
		reason = "local_tokenizer_failed"
		estimate.HistoryUnavailable = true
	}

	if previousID := strings.TrimSpace(gjson.ParseBytes(request["previous_response_id"]).String()); previousID != "" {
		priorTokens, known := s.openaiContextUsage.get(openAIContextUsageKey{apiKeyID: getAPIKeyIDFromContext(c), responseID: previousID}, time.Now())
		if known {
			// 历史 usage 含上一轮输出和可能重写的指令，只写入诊断，不加入本轮可见输入的阈值比较。
			estimate.HistoryTokens = priorTokens
		} else {
			estimate.HistoryUnavailable = true
		}
	}
	// 只对完整分词成功的可见部分执行限额；历史参考值、媒体和密文没有可靠 token 数，不能计入本轮阈值比较。
	visibleTokens := estimate.TextTokens + estimate.ToolTokens + estimate.FormatTokens
	rejected := estimateErr == nil && visibleTokens > limit
	// 先确定实际准入结果，再记录分项；分词失败时的部分计数不能被误记成拒绝。
	observeOpenAIContextEstimate(c, model, limit, estimate, reason, rejected)
	if rejected {
		return &OpenAIContextLimitError{Code: "context_length_exceeded", Message: fmt.Sprintf("Estimated visible input context for %s is %d tokens; the local limit is %d. Compact the conversation or reduce the input.", model, visibleTokens, limit)}
	}
	return nil
}

// admitOpenAIHTTPContext 在转发前返回可识别的客户端拒绝：常规请求返回 400，
// 已开始 SSE 时发送错误事件，WS HTTP 桥接则把拒绝交回 WS 入口发送错误事件。
// 三种路径都避免进入换号与账号降权流程。
func (s *OpenAIGatewayService) admitOpenAIHTTPContext(c *gin.Context, body []byte, model string, account *Account) error {
	err := s.checkOpenAIContextLimit(c, body, model, account)
	if err == nil {
		return nil
	}
	// WS HTTP bridge 复用 HTTP 构造器，但连接已经升级；把拒绝交回 WS 入口发送错误事件，
	// 避免向已升级的响应写入 HTTP JSON。
	if c != nil && c.GetBool("openai_ws_http_bridge") {
		return err
	}
	return s.rejectOpenAIHTTPContext(c, err.(*OpenAIContextLimitError))
}

// admitOpenAIHTTPContextJSON 在协议转换前保留原始 JSON 歧义校验；用量准入留到最终出站正文，
// 避免对稍后会被归一化或移除的输入做精确计数，也避免同一 HTTP 请求重复调用计数端点。
func (s *OpenAIGatewayService) admitOpenAIHTTPContextJSON(c *gin.Context, body []byte) error {
	if err := s.checkOpenAIContextJSON(body); err != nil {
		return s.rejectOpenAIHTTPContext(c, err.(*OpenAIContextLimitError))
	}
	return nil
}

// rejectOpenAIHTTPContext 将准入拒绝写成当前 HTTP/SSE 协议的错误，并标记为客户端业务限制。
func (s *OpenAIGatewayService) rejectOpenAIHTTPContext(c *gin.Context, refusal *OpenAIContextLimitError) error {
	MarkOpsClientBusinessLimited(c, OpsClientBusinessLimitedReasonLocalPolicyDenied)
	payload := gin.H{"error": gin.H{"type": "invalid_request_error", "code": refusal.Code, "message": refusal.Message}}
	// 排队心跳可能已提交 SSE 响应头，此时必须发协议错误事件，不能追加裸 JSON。
	if c.Writer.Written() && strings.Contains(c.Writer.Header().Get("Content-Type"), "text/event-stream") {
		payload["type"] = "error"
		c.SSEvent("error", payload)
		c.Writer.Flush()
	} else {
		c.JSON(http.StatusBadRequest, payload)
	}
	return refusal
}

// admitOpenAIWSContext 在发给上游前发送错误事件并返回策略违规关闭错误，
// 由调用方完成关闭；本地拒绝不能计入账号故障。
func (s *OpenAIGatewayService) admitOpenAIWSContext(ctx context.Context, c *gin.Context, conn *coderws.Conn, hooks *OpenAIWSIngressHooks, body []byte, model string, account *Account) error {
	err := s.checkOpenAIContextLimit(c, body, model, account)
	if err == nil {
		return nil
	}
	return s.rejectOpenAIWSContext(ctx, c, conn, hooks, err.(*OpenAIContextLimitError))
}

// rejectOpenAIWSContext 复用 JSON 校验失败和上下文超限的错误事件及关闭原因；
// 它只标记业务限流并返回关闭错误，不自行关闭连接。
func (s *OpenAIGatewayService) rejectOpenAIWSContext(ctx context.Context, c *gin.Context, conn *coderws.Conn, hooks *OpenAIWSIngressHooks, refusal *OpenAIContextLimitError) error {
	MarkOpsClientBusinessLimited(c, OpsClientBusinessLimitedReasonLocalPolicyDenied)
	event, _ := json.Marshal(gin.H{"type": "error", "status": 400, "error": gin.H{"type": "invalid_request_error", "code": refusal.Code, "message": refusal.Message}})
	writeCtx, cancel := newOpenAIWSDownstreamWriteContext(ctx, hooks, s.openAIWSWriteTimeout())
	defer cancel()
	if writeErr := conn.Write(writeCtx, coderws.MessageText, event); writeErr != nil {
		return NewOpenAIWSClientCloseError(coderws.StatusPolicyViolation, refusal.Code, errors.Join(refusal, writeErr))
	}
	return NewOpenAIWSClientCloseError(coderws.StatusPolicyViolation, refusal.Code, refusal)
}

// checkOpenAIContextJSON 拒绝所有层级的重复键，而不重写正文；这样 gjson、Go
// 协议转换器和上游就不会选择不同的 input/type。限额全关时保留原有入口行为。
func (s *OpenAIGatewayService) checkOpenAIContextJSON(body []byte) error {
	if s == nil || s.cfg == nil || (s.cfg.Gateway.OpenAISolInputTokenLimit <= 0 && s.cfg.Gateway.OpenAIAstraInputTokenLimit <= 0) {
		return nil
	}
	decoder := json.NewDecoder(bytes.NewReader(body))
	decoder.UseNumber()
	if err := checkOpenAIContextJSONValue(decoder); err != nil {
		return &OpenAIContextLimitError{Code: "context_usage_unavailable", Message: "Cannot count context consistently: invalid JSON or duplicate object keys. Resend JSON with unique keys at every level."}
	}
	if _, err := decoder.Token(); !errors.Is(err, io.EOF) {
		return &OpenAIContextLimitError{Code: "context_usage_unavailable", Message: "Cannot count context: expected one JSON value."}
	}
	return nil
}

// checkOpenAIContextJSONValue 逐层检查对象键；数组元素彼此独立，不把合法的同名字段跨项判重。
func checkOpenAIContextJSONValue(decoder *json.Decoder) error {
	token, err := decoder.Token()
	if err != nil {
		return err
	}
	delimiter, container := token.(json.Delim)
	if !container {
		return nil
	}
	switch delimiter {
	case '{':
		keys := make(map[string]struct{})
		for decoder.More() {
			keyToken, err := decoder.Token()
			if err != nil {
				return err
			}
			key, ok := keyToken.(string)
			if !ok {
				return errors.New("invalid JSON object key")
			}
			if _, exists := keys[key]; exists {
				return errors.New("duplicate JSON object key")
			}
			keys[key] = struct{}{}
			if err := checkOpenAIContextJSONValue(decoder); err != nil {
				return err
			}
		}
	case '[':
		for decoder.More() {
			if err := checkOpenAIContextJSONValue(decoder); err != nil {
				return err
			}
		}
	default:
		return errors.New("unexpected JSON delimiter")
	}
	_, err = decoder.Token()
	return err
}

// admitOpenAIWSContextJSON 在读取模型和事件类型前拒绝歧义正文，并沿用 WS 错误事件和关闭协议。
func (s *OpenAIGatewayService) admitOpenAIWSContextJSON(ctx context.Context, c *gin.Context, conn *coderws.Conn, hooks *OpenAIWSIngressHooks, body []byte) error {
	if err := s.checkOpenAIContextJSON(body); err != nil {
		return s.rejectOpenAIWSContext(ctx, c, conn, hooks, err.(*OpenAIContextLimitError))
	}
	return nil
}
