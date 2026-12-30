package service

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/Wei-Shaw/sub2api/internal/pkg/logger"
	"github.com/gin-gonic/gin"
	"github.com/tidwall/gjson"
	"github.com/tiktoken-go/tokenizer"
	"go.uber.org/zap"
)

// openAIContextEstimate 只描述本地可见内容，不能作为整个模型上下文的精确用量。
// 媒体和密文不按传输字符串分词，也不视为零 token；对应项数标记未计量部分。
type openAIContextEstimate struct {
	TextTokens          int  // 可见正文、工具调用和工具结果的估算 token 数，含消息边界开销。
	ToolTokens          int  // 工具定义及工具选择的估算 token 数。
	FormatTokens        int  // 输出格式定义的估算 token 数。
	HistoryTokens       int  // previous_response_id 的历史用量参考值，不保证等于本轮保留的历史。
	MediaItems          int  // 无法用文本分词器计量的图片、音频或文件项数。
	EncryptedItems      int  // 无法解密计量的推理或压缩项数。
	HistoryUnavailable  bool // 历史引用或 WS 独立写入的上下文无法在本地完整重建。
	TemplateUnavailable bool // prompt 引用的服务端模板正文未展开；variables 只代表其中可见的输入。
}

// estimateOpenAIContext 按正文与定义分别估算，保留未知部分，避免把 Base64 和密文膨胀为正文。
func estimateOpenAIContext(request map[string]json.RawMessage, model string) (openAIContextEstimate, error) {
	var estimate openAIContextEstimate
	codec, err := openAIInputTokensCodecForModel(model)
	if err != nil {
		return estimate, err
	}
	for field, raw := range request {
		value := gjson.ParseBytes(raw)
		if !value.Exists() || value.Type == gjson.Null {
			continue
		}
		switch strings.ToLower(field) {
		case "instructions", "input", "messages", "system":
			if err := estimate.countContent(codec, value); err != nil {
				return estimate, err
			}
		case "tools", "additional_tools", "tool_choice", "text", "response_format":
			// 先解码并规范化定义，避免同义的 Unicode/HTML 转义或对象键序改变准入结果。
			// 只修改本地解码副本；实际出站正文保持原样，数字精度由 UseNumber 保留。
			content := value.String()
			if value.Type != gjson.String {
				var definition any
				if err := decodeOpenAIJSONUseNumber(raw, &definition); err != nil {
					return estimate, err
				}

				// 遮罩是图片载荷，不是工具说明；只识别图片生成工具的已知位置，
				// 普通函数 Schema 中同名的 image_url/file_id 属性仍须完整计数。
				if strings.EqualFold(field, "tools") || strings.EqualFold(field, "additional_tools") {
					toolDefinitions, _ := definition.([]any)
					for _, item := range toolDefinitions {
						tool, ok := item.(map[string]any)
						if !ok || tool["type"] != "image_generation" {
							continue
						}
						mask, ok := tool["input_image_mask"].(map[string]any)
						if !ok {
							continue
						}
						hasMedia := false
						for _, key := range []string{"image_url", "file_id"} {
							if reference, ok := mask[key].(string); ok && reference != "" {
								delete(mask, key)
								hasMedia = true
							}
						}
						if hasMedia {
							estimate.MediaItems++
						}
					}
				}

				canonical, err := marshalOpenAIUpstreamJSON(definition)
				if err != nil {
					return estimate, err
				}
				content = string(canonical)
			}
			count, err := codec.Count(content)
			if err != nil {
				return estimate, err
			}
			if strings.EqualFold(field, "text") || strings.EqualFold(field, "response_format") {
				estimate.FormatTokens += count
			} else {
				estimate.ToolTokens += count
			}
		case "conversation":
			estimate.HistoryUnavailable = true
		case "prompt":
			// 模板正文保存在上游，不能把 ID 或版本号当作正文；仅统计可见变量，
			// 同时标记未展开部分，避免把变量计数当作完整模板用量。
			estimate.TemplateUnavailable = true
			var countErr error
			value.Get("variables").ForEach(func(_ gjson.Result, variable gjson.Result) bool {
				countErr = estimate.countContent(codec, variable)
				return countErr == nil
			})
			if countErr != nil {
				return estimate, countErr
			}
		}
	}
	return estimate, nil
}

// countContent 读取消息内容；传输元数据只计固定边界开销，工具结果中的 JSON 字符串仍完整计数。
func (estimate *openAIContextEstimate) countContent(codec tokenizer.Codec, value gjson.Result) error {
	if value.Type == gjson.Null {
		return nil
	}
	if value.IsArray() {
		for _, item := range value.Array() {
			if err := estimate.countContent(codec, item); err != nil {
				return err
			}
		}
		return nil
	}
	if !value.IsObject() {
		count, err := codec.Count(value.String())
		estimate.TextTokens += count
		return err
	}

	switch value.Get("type").String() {
	case "input_image", "image", "image_url", "input_audio", "audio", "output_audio", "input_file", "file", "document", "input_video", "video":
		estimate.MediaItems++
		return nil
	case "redacted_thinking":
		estimate.EncryptedItems++
		return nil
	case "item_reference":
		estimate.HistoryUnavailable = true
		return nil
	}
	if value.Get("role").Exists() {
		estimate.TextTokens += openAIResponsesInputItemTokenOverhead
	} else if value.Get("type").Exists() {
		estimate.TextTokens += openAIResponsesContentPartOverhead
	}
	var countErr error
	value.ForEach(func(key, child gjson.Result) bool {
		switch key.String() {
		case "encrypted_content":
			if child.String() != "" {
				estimate.EncryptedItems++
			}
		case "type", "role", "id", "call_id", "status", "phase", "annotations", "cache_control", "signature":
			// 这些字段描述协议、缓存或签名，不是模型看到的消息正文。
		default:
			countErr = estimate.countContent(codec, child)
		}
		return countErr == nil
	})
	return countErr
}

// countOpenAIContextAtUpstream 只调用官方 API Key 的 Responses 计数端点。
// OAuth 权限和第三方回退计数都不能证明精确；原生其他协议留给实际上游执行自己的上下文校验。
func (s *OpenAIGatewayService) countOpenAIContextAtUpstream(c *gin.Context, account *Account, request map[string]json.RawMessage, model string) (int, error) {
	if account == nil || account.Type != AccountTypeAPIKey || account.Platform != PlatformOpenAI || shouldEstimateOpenAIInputTokensLocally(account) {
		return 0, errors.New("upstream_exact_count_unavailable")
	}
	countRequest := make(map[string]json.RawMessage)
	for field, raw := range request {
		// Go 转换器可能识别大小写变体，原生上游则可能忽略；不把投影后的计数冒充原请求用量。
		if field != strings.ToLower(field) {
			return 0, errors.New("noncanonical_fields_require_local_estimate")
		}
		switch strings.ToLower(field) {
		case "prompt":
			// 计数端点没有模板展开契约；丢掉非空引用后得到的数字不能冒充完整输入。
			if value := gjson.ParseBytes(raw); value.Exists() && value.Type != gjson.Null {
				return 0, errors.New("prompt_template_unavailable")
			}
		case "messages", "system", "additional_tools", "response_format":
			return 0, errors.New("non_responses_context_requires_local_estimate")
		case "input", "instructions", "tools", "tool_choice", "text", "reasoning", "parallel_tool_calls", "personality", "previous_response_id", "conversation", "truncation":
			countRequest[strings.ToLower(field)] = raw
		}
	}
	countRequest["model"], _ = json.Marshal(model)
	body, err := json.Marshal(countRequest)
	if err != nil {
		return 0, fmt.Errorf("encode token count request: %w", err)
	}

	ctx := context.Background()
	if c != nil && c.Request != nil {
		ctx = c.Request.Context()
	}
	// 计数只是生成前的辅助请求；短超时避免计数服务异常拖住仍可服务的生成链路。
	ctx, cancel := context.WithTimeout(ctx, 3*time.Second)
	defer cancel()
	token, _, err := s.GetAccessToken(ctx, account)
	if err != nil {
		return 0, errors.New("token_count_credentials_unavailable")
	}
	upstreamRequest, err := s.buildInputTokensUpstreamRequest(ctx, c, account, body, token)
	if err != nil {
		return 0, errors.New("token_count_request_unavailable")
	}
	if s.httpUpstream == nil {
		return 0, errors.New("token_count_transport_unavailable")
	}
	proxyURL := ""
	if account.ProxyID != nil && account.Proxy != nil {
		proxyURL = account.Proxy.URL()
	}
	response, err := s.doOpenAIUpstream(upstreamRequest, proxyURL, account)
	if err != nil {
		return 0, errors.New("token_count_transport_failed")
	}
	if response == nil || response.Body == nil {
		return 0, errors.New("token_count_response_missing")
	}
	defer func() { _ = response.Body.Close() }()
	if response.StatusCode != http.StatusOK {
		// 计数失败不进入账号降权、换号或错误透传流程；生成请求仍可由原有链路处理。
		return 0, fmt.Errorf("token_count_http_%d", response.StatusCode)
	}
	responseBody, err := io.ReadAll(io.LimitReader(response.Body, 64*1024+1))
	if err != nil || len(responseBody) > 64*1024 {
		return 0, errors.New("token_count_response_unreadable")
	}
	var result struct {
		Object      string `json:"object"`       // 官方响应类型，必须为 response.input_tokens。
		InputTokens *int   `json:"input_tokens"` // 官方精确输入用量；指针区分缺失字段与合法的零。
	}
	if err := json.Unmarshal(responseBody, &result); err != nil || result.Object != "response.input_tokens" || result.InputTokens == nil || *result.InputTokens < 0 {
		return 0, errors.New("token_count_response_invalid")
	}
	return *result.InputTokens, nil
}

// observeOpenAIContextEstimate 只记录模型、数字和固定原因，不泄漏正文、密文、媒体或凭证。
// 实际拒绝保留默认级别可见的计数依据；其余估算诊断使用 DEBUG，计数依赖异常单独告警。
func observeOpenAIContextEstimate(c *gin.Context, model string, limit int, estimate openAIContextEstimate, reason string, rejected bool) {
	visibleTokens := estimate.TextTokens + estimate.ToolTokens + estimate.FormatTokens
	// 常规 OAuth/中转且估算完整、未超过阈值时，逐次记录只会制造噪音，因此不输出。
	needsLog := rejected || estimate.MediaItems > 0 || estimate.EncryptedItems > 0 ||
		estimate.HistoryUnavailable || estimate.TemplateUnavailable || reason != "upstream_exact_count_unavailable"
	if !needsLog {
		return
	}
	// 4xx 多为权限、模型或端点不支持，回退本地诊断即可；其余计数依赖失败需要 WARN。
	warn := (strings.HasPrefix(reason, "token_count_") && !strings.HasPrefix(reason, "token_count_http_4")) || reason == "local_tokenizer_failed"
	level := zap.DebugLevel
	if rejected {
		level = zap.InfoLevel
	}
	if warn {
		level = zap.WarnLevel
	}
	logger.L().Log(level, fmt.Sprintf("[%s] observeOpenAIContextEstimate local context input estimate", "OpenAI"),
		zap.Int64("api_key_id", getAPIKeyIDFromContext(c)), zap.String("model", model), zap.Int("limit", limit),
		zap.String("source", "local_estimate"), zap.String("reason", reason),
		zap.Int("visible_tokens", visibleTokens), zap.Bool("visible_input_over_limit", visibleTokens > limit),
		zap.Bool("rejected", rejected),
		zap.Int("text_tokens", estimate.TextTokens), zap.Int("tool_tokens", estimate.ToolTokens),
		zap.Int("format_tokens", estimate.FormatTokens), zap.Int("history_tokens", estimate.HistoryTokens),
		zap.Int("unmeasured_media_items", estimate.MediaItems), zap.Int("unmeasured_encrypted_items", estimate.EncryptedItems),
		zap.Bool("history_unavailable", estimate.HistoryUnavailable), zap.Bool("prompt_template_unavailable", estimate.TemplateUnavailable))
}
