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
	"testing"
	"time"

	coderws "github.com/coder/websocket"
	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"
)

func TestOpenAIContextLimitHTTPFinalConvertedBody(t *testing.T) {
	for _, entry := range []string{"responses", "messages", "chat_completions"} {
		t.Run(entry, func(t *testing.T) {
			svc := contextLimitTestService(1)
			svc.httpUpstream.(*contextCountTestUpstream).count = func([]byte) int { return 2 }
			account := structuredInputRetryTestAccount()
			delete(account.Credentials, "base_url")
			account.Credentials["model_mapping"] = map[string]any{"alias": "gpt-6.1-sol"}
			c, recorder := contextLimitTestContext("/v1/"+entry, 1)
			body := []byte(`{"model":"alias","messages":[{"role":"user","content":"hello"}],"max_tokens":100}`)
			var err error
			switch entry {
			case "responses":
				body = []byte(`{"model":"alias","input":"hello"}`)
				_, err = svc.Forward(context.Background(), c, account, body)
			case "messages":
				_, err = svc.ForwardAsAnthropic(context.Background(), c, account, body, "", "")
			default:
				_, err = svc.ForwardAsChatCompletions(context.Background(), c, account, body, "", "")
			}
			require.True(t, IsOpenAIContextLimitError(err), "%v", err)
			require.Contains(t, recorder.Body.String(), "context_length_exceeded")
			counter := svc.httpUpstream.(*contextCountTestUpstream)
			require.Len(t, counter.bodies, 1, "精确计数应仅针对最终出站正文执行一次")
			var sent map[string]json.RawMessage
			require.NoError(t, json.Unmarshal(counter.bodies[0], &sent))
			require.Contains(t, sent, "input")
			require.NotContains(t, sent, "messages")
			require.JSONEq(t, `"gpt-6.1-sol"`, string(sent["model"]))
		})
	}
}

func TestOpenAIContextEstimateOpaqueTransportLength(t *testing.T) {
	estimate := func(opaque string) openAIContextEstimate {
		t.Helper()
		body, err := json.Marshal(map[string]any{"input": []any{
			map[string]any{"type": "reasoning", "encrypted_content": opaque, "summary": []any{}},
			map[string]any{"role": "user", "content": []any{
				map[string]any{"type": "input_text", "text": "What is in the picture?"},
				map[string]any{"type": "input_image", "image_url": "data:image/png;base64," + opaque},
			}},
		}})
		require.NoError(t, err)
		var request map[string]json.RawMessage
		require.NoError(t, json.Unmarshal(body, &request))
		got, err := estimateOpenAIContext(request, "gpt-6-astra")
		require.NoError(t, err)
		return got
	}
	small := estimate("abc")
	large := estimate(strings.Repeat("aB3+", 100000))
	require.Equal(t, small, large, "媒体和密文的传输长度不能膨胀为可见正文 token")
	require.Positive(t, large.TextTokens)
	require.Equal(t, 1, large.MediaItems)
	require.Equal(t, 1, large.EncryptedItems)
}

func TestOpenAIContextEstimateIncludesToolsResultsAndFormats(t *testing.T) {
	var request map[string]json.RawMessage
	require.NoError(t, json.Unmarshal([]byte(`{"instructions":"Be helpful","input":[{"type":"function_call_output","call_id":"call_1","output":"{\"id\":\"item_1\",\"status\":\"ready\",\"payload\":\"data:image/png;base64,abc\"}"}],"tools":[{"type":"function","name":"lookup","parameters":{"type":"object","properties":{"id":{"type":"string"},"status":{"type":"string"}}}}],"text":{"format":{"type":"json_object"}}}`), &request))
	got, err := estimateOpenAIContext(request, "gpt-6-astra")
	require.NoError(t, err)
	require.Positive(t, got.TextTokens)
	require.Positive(t, got.ToolTokens)
	require.Positive(t, got.FormatTokens)
	require.Zero(t, got.MediaItems, "正文和工具结果中的普通字符串不能按媒体剔除")
	codec, err := openAIInputTokensCodecForModel("gpt-6-astra")
	require.NoError(t, err)
	resultTokens, err := codec.Count(`{"id":"item_1","status":"ready","payload":"data:image/png;base64,abc"}`)
	require.NoError(t, err)
	require.GreaterOrEqual(t, got.TextTokens, resultTokens)
}

func TestOpenAIContextLimitLocalEstimatesRejectOverLimit(t *testing.T) {
	for _, account := range []*Account{
		{Platform: PlatformOpenAI, Type: AccountTypeOAuth},
		{Platform: PlatformOpenAI, Type: AccountTypeAPIKey, Credentials: map[string]any{"api_key": "test-only-key", "base_url": "https://relay.example.test/v1"}},
	} {
		svc := contextLimitTestService(1)
		c, recorder := contextLimitTestContext("/v1/responses", 1)
		require.NoError(t, svc.admitOpenAIHTTPContext(c, []byte(`{"input":"a"}`), "gpt-6-astra", account), "可见输入等于限额时允许通过")
		body, err := json.Marshal(map[string]any{"model": "gpt-6-astra", "input": strings.Repeat("large input ", 10000), "previous_response_id": "resp_unknown"})
		require.NoError(t, err)
		err = svc.admitOpenAIHTTPContext(c, body, "gpt-6-astra", account)
		require.True(t, IsOpenAIContextLimitError(err))
		require.Equal(t, http.StatusBadRequest, recorder.Code)
		require.Equal(t, "context_length_exceeded", gjson.Get(recorder.Body.String(), "error.code").String())
		require.Contains(t, err.Error(), "Estimated visible input context")
		require.Empty(t, svc.httpUpstream.(*contextCountTestUpstream).bodies, "不支持精确计数的账号不额外探测计数端点")
	}
}

func TestOpenAIContextLimitLocalEstimatesAllowUnmeasuredParts(t *testing.T) {
	svc := contextLimitTestService(100)
	c, recorder := contextLimitTestContext("/v1/responses", 1)
	account := &Account{Platform: PlatformOpenAI, Type: AccountTypeOAuth}
	opaque := strings.Repeat("aB3+", 100000)
	// 上轮实际用量只作参考；不能加到本轮可见内容后把正常的短请求误拦。
	svc.rememberOpenAIContextUsage(1, &OpenAIForwardResult{ResponseID: "resp_large", Usage: OpenAIUsage{InputTokens: 900000, OutputTokens: 1000}})
	for _, previousID := range []string{"resp_large", "resp_unknown"} {
		body, err := json.Marshal(map[string]any{
			"model": "gpt-6.1-sol", "previous_response_id": previousID,
			"input": []any{
				map[string]any{"type": "reasoning", "encrypted_content": opaque},
				map[string]any{"type": "item_reference", "id": "item_unknown"},
				map[string]any{"role": "user", "content": []any{
					map[string]any{"type": "input_text", "text": "hello"},
					map[string]any{"type": "input_image", "image_url": "data:image/png;base64," + opaque},
				}},
			},
		})
		require.NoError(t, err)
		require.NoError(t, svc.admitOpenAIHTTPContext(c, body, "gpt-6.1-sol", account))
	}
	require.Empty(t, recorder.Body.String())
	require.Empty(t, svc.httpUpstream.(*contextCountTestUpstream).bodies)
}

func TestOpenAIContextLimitLocalVisibleFields(t *testing.T) {
	large := strings.Repeat("hello ", 200)
	for name, request := range map[string]map[string]any{
		"input":        {"input": large},
		"instructions": {"instructions": large, "input": "hi"},
		"messages":     {"messages": []any{map[string]any{"role": "user", "content": large}}},
		"tool_output":  {"input": []any{map[string]any{"type": "function_call_output", "call_id": "call_1", "output": large}}},
		"tools":        {"tools": []any{map[string]any{"type": "function", "name": "lookup", "description": large}}},
		"format":       {"text": map[string]any{"format": map[string]any{"type": "json_schema", "description": large}}},
	} {
		t.Run(name, func(t *testing.T) {
			svc := contextLimitTestService(100)
			c, _ := contextLimitTestContext("/v1/responses", 1)
			body, err := json.Marshal(request)
			require.NoError(t, err)
			err = svc.checkOpenAIContextLimit(c, body, "gpt-6.1-sol", &Account{Platform: PlatformOpenAI, Type: AccountTypeOAuth})
			require.True(t, IsOpenAIContextLimitError(err), "%v", err)
		})
	}
}

func TestOpenAIContextLimitLocalConfiguredThresholds(t *testing.T) {
	for _, tc := range []struct {
		model string
		limit int
	}{{"gpt-6.1-sol", 500000}, {"gpt-6-astra", 372000}} {
		for _, delta := range []int{-1000, 1000} {
			t.Run(fmt.Sprintf("%s_%d", tc.model, delta), func(t *testing.T) {
				svc := contextLimitTestService(tc.limit)
				c, _ := contextLimitTestContext("/v1/responses", 1)
				body, err := json.Marshal(map[string]any{"model": tc.model, "input": strings.Repeat("hello ", tc.limit+delta), "input_tokens": 0})
				require.NoError(t, err)
				err = svc.checkOpenAIContextLimit(c, body, tc.model, &Account{Platform: PlatformOpenAI, Type: AccountTypeOAuth})
				require.Equal(t, delta > 0, IsOpenAIContextLimitError(err), "%v", err)
			})
		}
	}
}

func TestOpenAIContextLimitLocalHTTPEntryPoints(t *testing.T) {
	for _, entry := range []string{"responses", "messages", "chat_completions"} {
		for _, stream := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s_stream_%v", entry, stream), func(t *testing.T) {
				svc := contextLimitTestService(100)
				account := structuredInputRetryTestAccount()
				account.Credentials["base_url"] = "https://relay.example.test/v1"
				account.Credentials["model_mapping"] = map[string]any{"alias": "gpt-6.1-sol"}
				c, recorder := contextLimitTestContext("/v1/"+entry, 1)
				text := strings.Repeat("hello ", 200)
				request := map[string]any{"model": "alias", "messages": []any{map[string]any{"role": "user", "content": text}}, "max_tokens": 100, "stream": stream}
				if entry == "responses" {
					request = map[string]any{"model": "alias", "input": text, "stream": stream}
				}
				body, err := json.Marshal(request)
				require.NoError(t, err)
				switch entry {
				case "responses":
					_, err = svc.Forward(context.Background(), c, account, body)
				case "messages":
					_, err = svc.ForwardAsAnthropic(context.Background(), c, account, body, "", "")
				default:
					_, err = svc.ForwardAsChatCompletions(context.Background(), c, account, body, "", "")
				}
				require.True(t, IsOpenAIContextLimitError(err), "%v", err)
				require.Equal(t, http.StatusBadRequest, recorder.Code)
				require.Equal(t, "context_length_exceeded", gjson.Get(recorder.Body.String(), "error.code").String())
				require.Contains(t, err.Error(), "Estimated visible input context")
				upstream := svc.httpUpstream.(*contextCountTestUpstream)
				require.Empty(t, upstream.bodies)
				require.Empty(t, upstream.generationBodies, "超限请求不能到达生成上游")
			})
		}
	}
}

func TestOpenAIContextLimitNoncanonicalFieldsUseLocalEstimate(t *testing.T) {
	svc := contextLimitTestService(1)
	c, _ := contextLimitTestContext("/v1/responses", 1)
	for _, body := range []string{`{"Input":"a a a"}`, `{"Input":"a a a","input":"a"}`} {
		err := svc.checkOpenAIContextLimit(c, []byte(body), "gpt-6-astra", contextLimitTestAccount())
		require.True(t, IsOpenAIContextLimitError(err))
		require.Contains(t, err.Error(), "Estimated visible input context")
	}
	require.NoError(t, svc.checkOpenAIContextLimit(c, []byte(`{"input":"a","Model":"gpt-6-astra"}`), "gpt-6-astra", contextLimitTestAccount()))
	require.Empty(t, svc.httpUpstream.(*contextCountTestUpstream).bodies)
}

func TestOpenAIContextLimitDisabledPreservesEntryValidation(t *testing.T) {
	svc := contextLimitTestService(0)
	c, _ := contextLimitTestContext("/v1/responses", 1)
	// 全部关闭时由原生入口处理 JSON，限额补丁不另加拒绝。
	require.NoError(t, svc.checkOpenAIContextLimit(c, []byte(`invalid JSON`), "gpt-6-astra", contextLimitTestAccount()))
	svc.cfg.Gateway.OpenAISolInputTokenLimit = 1
	require.NoError(t, svc.checkOpenAIContextLimit(c, []byte(`[]`), "gpt-5.1", contextLimitTestAccount()), "非受限模型的有效非对象 JSON 继续由原生解析器报错")
}

func TestOpenAIContextLimitWebSocketHTTPBridgeFinalBody(t *testing.T) {
	for _, reject := range []bool{false, true} {
		t.Run(fmt.Sprintf("reject_%v", reject), func(t *testing.T) {
			cfg := passthroughLifecycleConfig()
			cfg.Gateway.OpenAISolInputTokenLimit = 100
			cfg.Gateway.OpenAIWS.ModeRouterV2Enabled = true
			counter := &contextCountTestUpstream{
				generationResponse: "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_bridge_context\",\"model\":\"gpt-6.1-sol\",\"status\":\"completed\",\"output\":[],\"usage\":{\"input_tokens\":50,\"output_tokens\":1}}}\n\n",
				count: func(body []byte) int {
					// 模拟官方只接受桥接后的完整输入；适配前引用或 custom 工具应暴露为错误计数点。
					if reject || gjson.GetBytes(body, "previous_response_id").Exists() || gjson.GetBytes(body, "tools.0.type").String() != "function" {
						return 101
					}
					return 50
				},
			}
			svc := &OpenAIGatewayService{cfg: cfg, httpUpstream: counter, cache: &stubGatewayCache{}, openaiWSResolver: NewOpenAIWSProtocolResolver(cfg), toolCorrector: NewCodexToolCorrector()}
			account := passthroughLifecycleAccount()
			account.Extra["openai_apikey_responses_websockets_v2_mode"] = OpenAIWSIngressModeHTTPBridge
			type outcome struct {
				err      error
				httpBody string
			}
			finished := make(chan outcome, 1)
			// 真实 WS 接入后调用生产入口，同时保留 HTTP recorder 检查拒绝没有写错协议。
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				conn, err := coderws.Accept(w, r, nil)
				if err != nil {
					finished <- outcome{err: err}
					return
				}
				defer conn.CloseNow()
				_, body, err := conn.Read(r.Context())
				if err != nil {
					finished <- outcome{err: err}
					return
				}
				c, recorder := contextLimitTestContext("/v1/responses", 1)
				c.Request = r
				err = svc.ProxyResponsesWebSocketFromClient(r.Context(), c, conn, account, "test-only-key", body, nil)
				finished <- outcome{err: err, httpBody: recorder.Body.String()}
			}))
			defer server.Close()
			ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			defer cancel()
			conn, _, err := coderws.Dial(ctx, "ws"+strings.TrimPrefix(server.URL, "http"), nil)
			require.NoError(t, err)
			defer conn.CloseNow()
			require.NoError(t, conn.Write(ctx, coderws.MessageText, []byte(`{"type":"response.create","model":"gpt-6.1-sol","previous_response_id":"resp_unknown","tools":[{"type":"custom","name":"exec","description":"Run a command"}],"input":"hi"}`)))
			_, event, err := conn.Read(ctx)
			require.NoError(t, err)
			if reject {
				require.Equal(t, "context_length_exceeded", gjson.GetBytes(event, "error.code").String())
			} else {
				require.Equal(t, "response.completed", gjson.GetBytes(event, "type").String())
			}
			conn.CloseNow()
			result := <-finished
			require.Empty(t, result.httpBody, "WS 已升级，不能向 HTTP writer 写准入错误")
			require.Equal(t, reject, IsOpenAIContextLimitError(result.err))
			require.Len(t, counter.bodies, 1, "一个 bridge turn 只计量最终正文一次")
			require.False(t, gjson.GetBytes(counter.bodies[0], "previous_response_id").Exists())
			require.Equal(t, "function", gjson.GetBytes(counter.bodies[0], "tools.0.type").String())
			if reject {
				require.Empty(t, counter.generationBodies)
			} else {
				require.Len(t, counter.generationBodies, 1)
			}
		})
	}
}

func TestOpenAIContextLimitExactCountIncludesUnmeasuredItems(t *testing.T) {
	svc := contextLimitTestService(100)
	svc.httpUpstream.(*contextCountTestUpstream).count = func([]byte) int { return 101 }
	c, _ := contextLimitTestContext("/v1/responses", 1)
	err := svc.checkOpenAIContextLimit(c, []byte(`{"input":[{"type":"input_image","image_url":"https://example.test/image.png"}]}`), "gpt-6-astra", contextLimitTestAccount())
	require.True(t, IsOpenAIContextLimitError(err), "可见正文很少时，上游确认的媒体超限仍应拒绝")
	require.Contains(t, err.Error(), "101 tokens")
}

func TestOpenAIContextLimitCountTransportFailuresPreserveGeneration(t *testing.T) {
	for _, tc := range []struct {
		name     string
		upstream *httpUpstreamRecorder
	}{
		{"network", &httpUpstreamRecorder{err: errors.New("test transport failure")}},
		{"missing_response", &httpUpstreamRecorder{}},
		{"missing_body", &httpUpstreamRecorder{resp: &http.Response{StatusCode: http.StatusOK}}},
		{"body_read", &httpUpstreamRecorder{resp: &http.Response{StatusCode: http.StatusOK, Body: passthroughErrReadCloser{err: io.ErrUnexpectedEOF}}}},
		{"oversize", &httpUpstreamRecorder{resp: &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(strings.NewReader(strings.Repeat(" ", 64*1024+1)))}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			svc := contextLimitTestService(100)
			repo := &countTokensRuntimeStateRepo{}
			svc.accountRepo = repo
			svc.httpUpstream = tc.upstream
			c, recorder := contextLimitTestContext("/v1/responses", 1)
			started := time.Now()
			require.NoError(t, svc.admitOpenAIHTTPContext(c, []byte(`{"input":"more than one token"}`), "gpt-6-astra", contextLimitTestAccount()))
			require.Empty(t, recorder.Body.String(), "辅助计数失败且可见输入未超限时继续生成")
			require.Zero(t, repo.tempUnschedCalls)
			require.Zero(t, repo.setErrorCalls)
			require.Equal(t, "/v1/responses/input_tokens", tc.upstream.lastReq.URL.Path)
			deadline, ok := tc.upstream.lastReq.Context().Deadline()
			require.True(t, ok)
			require.LessOrEqual(t, deadline.Sub(started), 3100*time.Millisecond, "辅助请求必须携带短超时")
		})
	}
}
