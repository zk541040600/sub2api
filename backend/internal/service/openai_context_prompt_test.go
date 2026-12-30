package service

import (
	"encoding/json"
	"net/http"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestOpenAIContextPromptVariablesUseLocalLimit(t *testing.T) {
	svc := contextLimitTestService(100)
	account := contextLimitTestAccount()
	counter := svc.httpUpstream.(*contextCountTestUpstream)
	c, recorder := contextLimitTestContext("/v1/responses", 1)
	body, err := json.Marshal(map[string]any{
		"model": "gpt-6-astra",
		"input": "hi",
		"prompt": map[string]any{
			"id": "pmpt_test", "version": "1",
			"variables": map[string]any{"details": strings.Repeat("hello ", 200)},
		},
	})
	require.NoError(t, err)
	var request map[string]json.RawMessage
	require.NoError(t, json.Unmarshal(body, &request))

	// 模板未展开时不能把丢弃 prompt 后的小计数当成完整输入；可见变量仍须限额。
	_, err = svc.countOpenAIContextAtUpstream(c, account, request, "gpt-6-astra")
	require.EqualError(t, err, "prompt_template_unavailable")
	err = svc.admitOpenAIHTTPContext(c, body, "gpt-6-astra", account)
	require.True(t, IsOpenAIContextLimitError(err), "%v", err)
	require.Contains(t, err.Error(), "Estimated visible input context")
	require.Equal(t, http.StatusBadRequest, recorder.Code)
	require.Empty(t, counter.bodies, "不发送缺失模板内容的官方计数请求")
}

func TestOpenAIContextPromptUnknownTemplateAllowsShortVariables(t *testing.T) {
	body := []byte(`{"model":"gpt-6-astra","input":"hi","prompt":{"id":"pmpt_template_reference","version":"42","variables":{"customer_question":"ok"}}}`)
	var request map[string]json.RawMessage
	require.NoError(t, json.Unmarshal(body, &request))
	estimate, err := estimateOpenAIContext(request, "gpt-6-astra")
	require.NoError(t, err)
	require.True(t, estimate.TemplateUnavailable)

	// 变量名、模板 ID 和版本只是引用；可见用量应等于输入正文与变量值之和。
	var visibleRequest map[string]json.RawMessage
	require.NoError(t, json.Unmarshal([]byte(`{"input":["hi","ok"]}`), &visibleRequest))
	visibleEstimate, err := estimateOpenAIContext(visibleRequest, "gpt-6-astra")
	require.NoError(t, err)
	require.Equal(t, visibleEstimate.TextTokens, estimate.TextTokens)

	svc := contextLimitTestService(100)
	c, recorder := contextLimitTestContext("/v1/responses", 1)
	require.NoError(t, svc.admitOpenAIHTTPContext(c, body, "gpt-6-astra", contextLimitTestAccount()))
	require.Empty(t, recorder.Body.String(), "未知模板本身不拒绝可见输入很短的请求")
	require.Empty(t, svc.httpUpstream.(*contextCountTestUpstream).bodies)
}

func TestOpenAIContextPromptImageVariableRemainsUnmeasured(t *testing.T) {
	estimate := func(opaque string) openAIContextEstimate {
		t.Helper()
		body, err := json.Marshal(map[string]any{
			"input": "hi",
			"prompt": map[string]any{
				"id": "pmpt_test",
				"variables": map[string]any{
					"image": map[string]any{"type": "input_image", "image_url": "data:image/png;base64," + opaque},
				},
			},
		})
		require.NoError(t, err)
		var request map[string]json.RawMessage
		require.NoError(t, json.Unmarshal(body, &request))
		got, err := estimateOpenAIContext(request, "gpt-6-astra")
		require.NoError(t, err)
		return got
	}

	small := estimate("abc")
	large := estimate(strings.Repeat("aB3+", 10000))
	require.Equal(t, small, large, "模板图片变量的 Base64 长度不能膨胀为正文 token")
	require.True(t, large.TemplateUnavailable)
	require.Equal(t, 1, large.MediaItems)
	require.Positive(t, large.TextTokens)
}
