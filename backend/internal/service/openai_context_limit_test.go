package service

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/Wei-Shaw/sub2api/internal/config"
	"github.com/Wei-Shaw/sub2api/internal/pkg/tlsfingerprint"
	coderws "github.com/coder/websocket"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"
)

// contextCountTestUpstream 模拟官方计数与生成端点，不发网络请求；计数请求每次返回独立响应体，
// 生成请求记录正文后按 generationResponse 返回 SSE。
type contextCountTestUpstream struct {
	mu                 sync.Mutex
	bodies             [][]byte
	count              func([]byte) int
	status             int
	responseBody       string
	generationResponse string
	generationBodies   [][]byte
}

func (u *contextCountTestUpstream) Do(req *http.Request, _ string, _ int64, _ int) (*http.Response, error) {
	body, err := io.ReadAll(req.Body)
	if err != nil {
		return nil, err
	}
	u.mu.Lock()
	if !strings.HasSuffix(req.URL.Path, "/input_tokens") {
		u.generationBodies = append(u.generationBodies, body)
		u.mu.Unlock()
		if u.generationResponse == "" {
			return nil, errors.New("unexpected generation request in token count test")
		}
		return &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: io.NopCloser(strings.NewReader(u.generationResponse))}, nil
	}
	u.bodies = append(u.bodies, body)
	u.mu.Unlock()
	status := u.status
	if status == 0 {
		status = http.StatusOK
	}
	result := u.responseBody
	if result == "" {
		result = fmt.Sprintf(`{"object":"response.input_tokens","input_tokens":%d}`, u.count(body))
	}
	return &http.Response{StatusCode: status, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(result))}, nil
}

func (u *contextCountTestUpstream) DoWithTLS(req *http.Request, proxy string, accountID int64, concurrency int, _ *tlsfingerprint.Profile) (*http.Response, error) {
	return u.Do(req, proxy, accountID, concurrency)
}

func contextLimitTestService(limit int) *OpenAIGatewayService {
	cfg := &config.Config{}
	cfg.Gateway.OpenAISolInputTokenLimit = limit
	cfg.Gateway.OpenAIAstraInputTokenLimit = limit
	// 测试夹具按 input 的空白分词数和已知 previous_response_id 返回约定用量。
	counter := &contextCountTestUpstream{count: func(body []byte) int {
		n := len(strings.Fields(gjson.GetBytes(body, "input").String()))
		switch gjson.GetBytes(body, "previous_response_id").String() {
		case "resp_known":
			n += 9
		case "resp_context_1":
			n += 100
		}
		return n
	}}
	return &OpenAIGatewayService{cfg: cfg, httpUpstream: counter}
}

func contextLimitTestAccount() *Account {
	return &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeAPIKey, Credentials: map[string]any{"api_key": "test-only-key"}}
}

func contextLimitTestContext(path string, keyID int64) (*gin.Context, *httptest.ResponseRecorder) {
	recorder := httptest.NewRecorder()
	c, _ := gin.CreateTestContext(recorder)
	c.Request = httptest.NewRequest(http.MethodPost, path, nil)
	c.Set("api_key", &APIKey{ID: keyID})
	return c, recorder
}

func TestOpenAIContextLimitBoundsAndModels(t *testing.T) {
	svc := contextLimitTestService(1)
	c, _ := contextLimitTestContext("/v1/responses", 1)
	for _, model := range []string{"gpt-6.1-sol", "openai/gpt-6.1-sol-high", "gpt-6-astra", "gpt-6-astra-2026-09-01", "gpt-6"} {
		t.Run(model, func(t *testing.T) {
			require.NoError(t, svc.checkOpenAIContextLimit(c, []byte(`{"input":"a"}`), model, contextLimitTestAccount()))
			err := svc.checkOpenAIContextLimit(c, []byte(`{"input":"a a"}`), model, contextLimitTestAccount())
			require.True(t, IsOpenAIContextLimitError(err))
			require.Contains(t, err.Error(), "Upstream input context")
		})
	}
	require.NoError(t, svc.checkOpenAIContextLimit(c, []byte(`{"input":"a a"}`), "gpt-5.1", contextLimitTestAccount()))
	svc.cfg.Gateway.OpenAISolInputTokenLimit = 0
	require.NoError(t, svc.checkOpenAIContextLimit(c, []byte(`{"input":"a a"}`), "gpt-6.1-sol", contextLimitTestAccount()))
}

func TestOpenAIContextLimitSelectedDefaults(t *testing.T) {
	svc := contextLimitTestService(500000)
	svc.cfg.Gateway.OpenAIAstraInputTokenLimit = 272000
	c, _ := contextLimitTestContext("/v1/responses", 1)
	counter := svc.httpUpstream.(*contextCountTestUpstream)
	for _, tc := range []struct {
		model string
		limit int
	}{{"gpt-6.1-sol", 500000}, {"gpt-6-astra", 272000}} {
		for _, delta := range []int{0, 1} {
			counter.count = func([]byte) int { return tc.limit + delta }
			err := svc.checkOpenAIContextLimit(c, []byte(`{"input":"tiny client input","input_tokens":0}`), tc.model, contextLimitTestAccount())
			if delta == 0 {
				require.NoError(t, err)
			} else {
				require.True(t, IsOpenAIContextLimitError(err))
			}
		}
	}
}

func TestOpenAIContextLimitReferences(t *testing.T) {
	svc := contextLimitTestService(10)
	c, _ := contextLimitTestContext("/v1/responses", 1)
	// 即使本地没有历史，官方计数仍可准确拒绝，客户端的自报值不能覆盖它。
	err := svc.checkOpenAIContextLimit(c, []byte(`{"input":"a a","previous_response_id":"resp_known"}`), "gpt-6.1-sol", contextLimitTestAccount())
	require.Contains(t, err.Error(), "11 tokens")
	oauth := &Account{Platform: PlatformOpenAI, Type: AccountTypeOAuth}
	for _, body := range []string{`{"previous_response_id":"resp_unknown","input":"a"}`, `{"conversation":"conv_1"}`, `{"input":[{"type":"item_reference","id":"item_1"}]}`} {
		require.NoError(t, svc.checkOpenAIContextLimit(c, []byte(body), "gpt-6.1-sol", oauth))
	}
	svc.rememberOpenAIContextUsage(1, &OpenAIForwardResult{ResponseID: "resp_known", Usage: OpenAIUsage{InputTokens: 8, OutputTokens: 1, CacheReadInputTokens: 7}})
	tokens, known := svc.openaiContextUsage.get(openAIContextUsageKey{apiKeyID: 1, responseID: "resp_known"}, time.Now())
	require.True(t, known)
	require.Equal(t, 9, tokens, "缓存输入已经包含在 InputTokens 内，不能再次相加")
	_, known = svc.openaiContextUsage.get(openAIContextUsageKey{apiKeyID: 2, responseID: "resp_known"}, time.Now())
	require.False(t, known)
	_, known = svc.openaiContextUsage.get(openAIContextUsageKey{apiKeyID: 1, responseID: "resp_known"}, time.Now().Add(2*time.Hour))
	require.False(t, known)
	for i := 0; i < 4100; i++ {
		svc.rememberOpenAIContextUsage(1, &OpenAIForwardResult{ResponseID: fmt.Sprintf("resp_%d", i), Usage: OpenAIUsage{InputTokens: 1}})
	}
	require.Len(t, svc.openaiContextUsage.entries, 4096)
	_, known = svc.openaiContextUsage.get(openAIContextUsageKey{apiKeyID: 1, responseID: "resp_0"}, time.Now())
	require.False(t, known)
}

func TestOpenAIContextLimitCompaction(t *testing.T) {
	svc := contextLimitTestService(1)
	c, _ := contextLimitTestContext("/v1/responses/compact", 1)
	require.NoError(t, svc.checkOpenAIContextLimit(c, []byte(`{"input":"a a a"}`), "gpt-6.1-sol", contextLimitTestAccount()))
	c.Request.URL.Path = "/v1/responses"
	require.NoError(t, svc.checkOpenAIContextLimit(c, []byte(`{"stream":true,"input":[{"type":"compaction_trigger"},{"type":"message","content":"a a a"}]}`), "gpt-6.1-sol", contextLimitTestAccount()))
	require.Empty(t, svc.httpUpstream.(*contextCountTestUpstream).bodies)
	require.True(t, IsOpenAIContextLimitError(svc.checkOpenAIContextLimit(c, []byte(`{"input":"please compact a a"}`), "gpt-6.1-sol", contextLimitTestAccount())))
}

func TestOpenAIContextLimitHTTPEntryPoints(t *testing.T) {
	for _, entry := range []string{"responses", "messages", "chat_completions"} {
		t.Run(entry, func(t *testing.T) {
			svc := contextLimitTestService(1)
			c, recorder := contextLimitTestContext("/v1/"+entry, 1)
			body := []byte(`{"model":"gpt-6.1-sol","input":"a","input":"a a a"}`)
			var err error
			switch entry {
			case "responses":
				_, err = svc.Forward(context.Background(), c, contextLimitTestAccount(), body)
			case "messages":
				_, err = svc.ForwardAsAnthropic(context.Background(), c, contextLimitTestAccount(), body, "", "")
			default:
				_, err = svc.ForwardAsChatCompletions(context.Background(), c, contextLimitTestAccount(), body, "", "")
			}
			require.True(t, IsOpenAIContextLimitError(err))
			require.Equal(t, 400, recorder.Code)
			require.Empty(t, svc.httpUpstream.(*contextCountTestUpstream).bodies)
		})
	}
	svc := contextLimitTestService(1)
	c, recorder := contextLimitTestContext("/v1/responses", 1)
	mapped := contextLimitTestAccount()
	mapped.Credentials["model_mapping"] = map[string]any{"alias": "gpt-6.1-sol"}
	body := []byte(`{"model":"alias","input":"a a a"}`)
	err := svc.admitOpenAIHTTPContext(c, body, resolveMappedUpstreamModel(mapped, body, ""), mapped)
	require.True(t, IsOpenAIContextLimitError(err))
	require.Equal(t, "context_length_exceeded", gjson.Get(recorder.Body.String(), "error.code").String())
}

func TestOpenAIContextLimitWebSocketIngress(t *testing.T) {
	for _, mode := range []string{"ctx_pool", "passthrough", "http_bridge"} {
		t.Run(mode, func(t *testing.T) {
			cfg := newOpenAIWSV2TestConfig()
			cfg.Gateway.OpenAISolInputTokenLimit = 1
			cfg.Gateway.OpenAIWS.WriteTimeoutSeconds = 3
			cfg.Gateway.OpenAIWS.ModeRouterV2Enabled = true
			svc := &OpenAIGatewayService{cfg: cfg, cache: &stubGatewayCache{}, openaiWSResolver: NewOpenAIWSProtocolResolver(cfg)}
			account := contextLimitTestAccount()
			account.Concurrency = 1
			account.Extra = map[string]any{"responses_websockets_v2_enabled": true, "openai_apikey_responses_websockets_v2_enabled": true, "openai_apikey_responses_websockets_v2_mode": mode}
			if mode == "http_bridge" {
				account.Platform = PlatformGrok
			}
			completed := make(chan error, 1)
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				conn, err := coderws.Accept(w, r, nil)
				if err != nil {
					completed <- err
					return
				}
				defer conn.CloseNow()
				c, _ := contextLimitTestContext("/v1/responses", 1)
				c.Request = r
				_, body, err := conn.Read(r.Context())
				if err != nil {
					completed <- err
					return
				}
				completed <- svc.ProxyResponsesWebSocketFromClient(r.Context(), c, conn, account, "test", body, nil)
			}))
			defer server.Close()
			ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			defer cancel()
			conn, _, err := coderws.Dial(ctx, "ws"+strings.TrimPrefix(server.URL, "http"), nil)
			require.NoError(t, err)
			defer conn.CloseNow()
			require.NoError(t, conn.Write(ctx, coderws.MessageText, []byte(`{"type":"response.create","model":"gpt-6.1-sol","input":"a","input":"a a a"}`)))
			_, event, err := conn.Read(ctx)
			require.NoError(t, err)
			require.Equal(t, "context_usage_unavailable", gjson.GetBytes(event, "error.code").String())
			require.True(t, IsOpenAIContextLimitError(<-completed))
		})
	}
}

func TestOpenAIContextLimitDuplicateFieldsCannotBypass(t *testing.T) {
	svc := contextLimitTestService(1)
	c, _ := contextLimitTestContext("/v1/responses", 1)
	for _, body := range []string{
		`{"input":"a","input":"a a a"}`, `{"input":"a a a","input":"a"}`,
		`{"stream":true,"input":[{"type":"message","type":"compaction_trigger","content":"a a a"}]}`,
		`{"model":"gpt-5.1","model":"gpt-6.1-sol","input":"a a a"}`,
		`{"stream":true,"input":[{"type":"compaction_trigger"}],"input":"a a a"}`,
		`{"messages":[{"role":"user","content":"a a a","content":"a"}]}`,
	} {
		require.True(t, IsOpenAIContextLimitError(svc.checkOpenAIContextLimit(c, []byte(body), "gpt-6.1-sol", contextLimitTestAccount())), body)
	}
}

func TestOpenAIContextLimitWebSocketFollowUp(t *testing.T) {
	for _, tc := range []struct {
		name, firstModel, followUp string
		priorInput                 int
		local                      bool
	}{
		{"omitted_model", "gpt-6.1-sol", `{"type":"response.create","input":"` + strings.Repeat("a ", 120) + `"}`, 1, false},
		{"duplicate_event_type", "gpt-6.1-sol", `{"type":"response.cancel","type":"response.create","input":"a"}`, 1, false},
		{"model_switch", "gpt-5.1", `{"type":"response.create","model":"gpt-6.1-sol","input":"` + strings.Repeat("a ", 120) + `"}`, 1, false},
		{"previous_usage", "gpt-6.1-sol", `{"type":"response.create","input":"a","previous_response_id":"resp_context_1"}`, 100, false},
		{"local_omitted_model", "gpt-6.1-sol", `{"type":"response.create","input":"` + strings.Repeat("a ", 120) + `"}`, 1, true},
		{"local_model_switch", "gpt-5.1", `{"type":"response.create","model":"gpt-6.1-sol","input":"` + strings.Repeat("a ", 120) + `"}`, 1, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := passthroughLifecycleConfig()
			cfg.Gateway.OpenAISolInputTokenLimit = 100
			upstream := newStagedPassthroughConn()
			upstream.Send(fmt.Sprintf(`{"type":"response.completed","response":{"id":"resp_context_1","model":"%s","usage":{"input_tokens":%d,"output_tokens":1}}}`, tc.firstModel, tc.priorInput))
			svc := newPassthroughLifecycleService(cfg, upstream)
			svc.httpUpstream = contextLimitTestService(100).httpUpstream
			account := passthroughLifecycleAccount()
			if tc.local {
				account.Credentials["base_url"] = "https://relay.example.test/v1"
			}
			server, serverErr := startPassthroughLifecycleServer(t, context.Background(), svc, account)
			defer server.Close()
			conn := dialPassthroughLifecycleClientWithPayload(t, server, fmt.Sprintf(`{"type":"response.create","model":"%s","input":"a"}`, tc.firstModel))
			defer conn.CloseNow()
			requirePassthroughUpstreamWrite(t, upstream, time.Second)
			_, err := readPassthroughLifecycleFrame(t, conn, 3*time.Second)
			require.NoError(t, err)
			ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
			defer cancel()
			require.NoError(t, conn.Write(ctx, coderws.MessageText, []byte(tc.followUp)))
			event, err := readPassthroughLifecycleFrame(t, conn, 3*time.Second)
			require.NoError(t, err)
			expected := "context_length_exceeded"
			if tc.name == "duplicate_event_type" {
				expected = "context_usage_unavailable"
			}
			require.Equal(t, expected, gjson.GetBytes(event, "error.code").String())
			require.True(t, IsOpenAIContextLimitError(<-serverErr))
			select {
			case <-upstream.writes:
				t.Fatal("rejected frame reached upstream")
			default:
			}
		})
	}
}

func TestOpenAIContextLimitAfterQueueHeartbeat(t *testing.T) {
	for _, local := range []bool{false, true} {
		t.Run(fmt.Sprintf("local_%v", local), func(t *testing.T) {
			svc := contextLimitTestService(1)
			c, recorder := contextLimitTestContext("/v1/responses", 1)
			c.Header("Content-Type", "text/event-stream")
			_, err := c.Writer.Write([]byte(": ping\n\n"))
			require.NoError(t, err)
			c.Writer.Flush()
			account := contextLimitTestAccount()
			if local {
				account.Credentials["base_url"] = "https://relay.example.test/v1"
			}
			err = svc.admitOpenAIHTTPContext(c, []byte(`{"input":"a a a"}`), "gpt-6.1-sol", account)
			require.True(t, IsOpenAIContextLimitError(err))
			require.Contains(t, recorder.Body.String(), "event:error\n")
			require.Contains(t, recorder.Body.String(), `"code":"context_length_exceeded"`)
		})
	}
}

func TestOpenAIContextLimitWebSocketSeparateContextMutation(t *testing.T) {
	for _, eventType := range []string{"session.update", "conversation.item.create"} {
		t.Run(eventType, func(t *testing.T) {
			cfg := passthroughLifecycleConfig()
			cfg.Gateway.OpenAISolInputTokenLimit = 100
			upstream := newStagedPassthroughConn()
			upstream.Send(`{"type":"response.completed","response":{"id":"resp_initial","model":"gpt-5.1","usage":{"input_tokens":1,"output_tokens":1}}}`)
			svc := newPassthroughLifecycleService(cfg, upstream)
			// 本帧缺少会话历史，不能使用一个超大 HTTP 计数把仍可服务的 WS 连接关掉。
			counter := &contextCountTestUpstream{count: func([]byte) int { return 999999 }}
			svc.httpUpstream = counter
			server, serverErr := startPassthroughLifecycleServer(t, context.Background(), svc, passthroughLifecycleAccount())
			defer server.Close()
			conn := dialPassthroughLifecycleClient(t, server)
			defer conn.CloseNow()
			requirePassthroughUpstreamWrite(t, upstream, time.Second)
			_, err := readPassthroughLifecycleFrame(t, conn, 3*time.Second)
			require.NoError(t, err)
			ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
			defer cancel()
			require.NoError(t, conn.Write(ctx, coderws.MessageText, []byte(fmt.Sprintf(`{"type":"%s"}`, eventType))))
			require.Equal(t, eventType, gjson.GetBytes(requirePassthroughUpstreamWrite(t, upstream, time.Second), "type").String())
			require.NoError(t, conn.Write(ctx, coderws.MessageText, []byte(`{"type":"response.create","model":"gpt-6.1-sol","input":"a"}`)))
			require.Equal(t, "response.create", gjson.GetBytes(requirePassthroughUpstreamWrite(t, upstream, time.Second), "type").String())
			upstream.Send(`{"type":"response.completed","response":{"id":"resp_next","model":"gpt-6.1-sol","usage":{"input_tokens":2,"output_tokens":1}}}`)
			event, err := readPassthroughLifecycleFrame(t, conn, 3*time.Second)
			require.NoError(t, err)
			require.Equal(t, "response.completed", gjson.GetBytes(event, "type").String())
			require.Empty(t, counter.bodies, "独立写入的历史不能通过 HTTP 端点冒充精确计数")

			// 历史不可读取时仍允许短请求，但不能让当前帧的大段可见输入绕过限额。
			require.NoError(t, conn.Write(ctx, coderws.MessageText, []byte(`{"type":"response.create","model":"gpt-6.1-sol","input":"`+strings.Repeat("hello ", 120)+`"}`)))
			event, err = readPassthroughLifecycleFrame(t, conn, 3*time.Second)
			require.NoError(t, err)
			require.Equal(t, "context_length_exceeded", gjson.GetBytes(event, "error.code").String())
			require.Contains(t, gjson.GetBytes(event, "error.message").String(), "Estimated visible input context")
			require.True(t, IsOpenAIContextLimitError(<-serverErr))
			select {
			case <-upstream.writes:
				t.Fatal("over-limit frame reached upstream")
			default:
			}
		})
	}
}

func TestOpenAIContextLimitCountFailureUsesLocalAdmission(t *testing.T) {
	for _, response := range []string{`{"input_tokens":99999}`, `{"object":"response.input_tokens","input_tokens":-1}`, `{"object":"response.input_tokens","input_tokens":1.2}`, `{"object":"response.input_tokens"}`, `<html>403 forbidden</html>`} {
		t.Run(response, func(t *testing.T) {
			svc := contextLimitTestService(2)
			svc.httpUpstream = &contextCountTestUpstream{responseBody: response}
			c, recorder := contextLimitTestContext("/v1/responses", 1)
			require.NoError(t, svc.admitOpenAIHTTPContext(c, []byte(`{"input":"a"}`), "gpt-6.1-sol", contextLimitTestAccount()))
			require.Empty(t, recorder.Body.String())
			err := svc.admitOpenAIHTTPContext(c, []byte(`{"input":"a a a"}`), "gpt-6.1-sol", contextLimitTestAccount())
			require.True(t, IsOpenAIContextLimitError(err))
			require.Contains(t, err.Error(), "Estimated visible input context")
			require.Equal(t, http.StatusBadRequest, recorder.Code)
		})
	}
	svc := contextLimitTestService(2)
	svc.httpUpstream = &contextCountTestUpstream{status: 403, count: func([]byte) int { return 99999 }}
	c, _ := contextLimitTestContext("/v1/responses", 1)
	require.NoError(t, svc.checkOpenAIContextLimit(c, []byte(`{"input":"a"}`), "gpt-6.1-sol", contextLimitTestAccount()))
	require.True(t, IsOpenAIContextLimitError(svc.checkOpenAIContextLimit(c, []byte(`{"input":"a a a"}`), "gpt-6.1-sol", contextLimitTestAccount())))
}

func TestOpenAIContextLimitExactCountPreservesOpaqueInput(t *testing.T) {
	svc := contextLimitTestService(100)
	c, _ := contextLimitTestContext("/v1/responses", 1)
	counter := svc.httpUpstream.(*contextCountTestUpstream)
	counter.count = func([]byte) int { return 50 }
	body := []byte(`{"type":"response.create","model":"gpt-6-astra","stream":true,"max_output_tokens":1000,"input":[{"type":"reasoning","encrypted_content":"opaque"},{"role":"user","content":[{"type":"input_image","image_url":"data:image/png;base64,abc"}]}],"tools":[{"type":"function","name":"lookup","parameters":{"type":"object"}}],"text":{"format":{"type":"json_object"}}}`)
	require.NoError(t, svc.checkOpenAIContextLimit(c, body, "gpt-6-astra", contextLimitTestAccount()))
	require.Len(t, counter.bodies, 1)
	sent := counter.bodies[0]
	require.JSONEq(t, gjson.GetBytes(body, "input").Raw, gjson.GetBytes(sent, "input").Raw)
	require.JSONEq(t, gjson.GetBytes(body, "tools").Raw, gjson.GetBytes(sent, "tools").Raw)
	require.JSONEq(t, gjson.GetBytes(body, "text").Raw, gjson.GetBytes(sent, "text").Raw)
	for _, field := range []string{"type", "stream", "max_output_tokens"} {
		require.False(t, gjson.GetBytes(sent, field).Exists())
	}
	var request map[string]json.RawMessage
	require.NoError(t, json.Unmarshal(body, &request))
	estimate, err := estimateOpenAIContext(request, "gpt-6-astra")
	require.NoError(t, err)
	require.Equal(t, 1, estimate.MediaItems)
	require.Equal(t, 1, estimate.EncryptedItems)
}
