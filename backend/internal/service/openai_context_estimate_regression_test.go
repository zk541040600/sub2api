package service

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"
)

// TestOpenAIContextEstimateRegressionEquivalentDefinitions 保证同义 JSON 的传输写法
// 不改变本地计数和限额结果，避免 Unicode 转义、缩进或键序把正常输入误判成超限。
func TestOpenAIContextEstimateRegressionEquivalentDefinitions(t *testing.T) {
	description := strings.Repeat("你好 <字段>& ", 16)
	schema := `{"type":"object","properties":{"image_url":{"type":"string","description":"` + description + `"},"sequence":{"type":"integer","enum":[9007199254740993,123456789012345678901234567890123456789]}},"required":["sequence"],"additionalProperties":false}`
	reorderedSchema := `{"additionalProperties":false,"required":["sequence"],"properties":{"sequence":{"enum":[9007199254740993,123456789012345678901234567890123456789],"type":"integer"},"image_url":{"description":"` + description + `","type":"string"}},"type":"object"}`
	escaped := strings.NewReplacer("你好", `\u4f60\u597d`, "字段", `\u5b57\u6bb5`, "<", `\u003c`, ">", `\u003e`, "&", `\u0026`)

	for _, definition := range []struct {
		field     string
		raw       string
		reordered string
	}{
		{
			field:     "tools",
			raw:       `[{"type":"function","name":"lookup","parameters":` + schema + `}]`,
			reordered: `[{"parameters":` + reorderedSchema + `,"name":"lookup","type":"function"}]`,
		},
		{
			field:     "text",
			raw:       `{"format":{"type":"json_schema","name":"answer","schema":` + schema + `,"strict":true},"verbosity":"medium"}`,
			reordered: `{"verbosity":"medium","format":{"strict":true,"schema":` + reorderedSchema + `,"name":"answer","type":"json_schema"}}`,
		},
		{
			field:     "response_format",
			raw:       `{"type":"json_schema","json_schema":{"name":"answer","schema":` + schema + `,"strict":true}}`,
			reordered: `{"json_schema":{"strict":true,"schema":` + reorderedSchema + `,"name":"answer"},"type":"json_schema"}`,
		},
	} {
		t.Run(definition.field, func(t *testing.T) {
			bodyFor := func(raw string) []byte {
				return []byte(`{"model":"gpt-6-astra","input":"hello","` + definition.field + `":` + raw + `}`)
			}
			baseBody := bodyFor(definition.raw)
			baseEstimate := contextEstimateRegression(t, baseBody)
			limit := baseEstimate.TextTokens + baseEstimate.ToolTokens + baseEstimate.FormatTokens
			require.Greater(t, limit, 1)
			var expected any
			require.NoError(t, decodeOpenAIJSONUseNumber(baseBody, &expected))

			var indented bytes.Buffer
			require.NoError(t, json.Indent(&indented, bodyFor(escaped.Replace(definition.reordered)), "", "  "))
			for _, variant := range []struct {
				name string
				body []byte
			}{
				{"utf8", baseBody},
				{"unicode_escaped", bodyFor(escaped.Replace(definition.raw))},
				{"reordered", bodyFor(definition.reordered)},
				{"escaped_reordered_indented", indented.Bytes()},
			} {
				t.Run(variant.name, func(t *testing.T) {
					var decoded any
					require.NoError(t, decodeOpenAIJSONUseNumber(variant.body, &decoded))
					require.Equal(t, expected, decoded, "先确认比较的是同义请求，并保留超过 float64 精度的整数")
					require.Equal(t, baseEstimate, contextEstimateRegression(t, variant.body))

					// 同一份内容在阈值处放行，超过一 token 时均返回同一 HTTP 错误。
					requireContextEstimateAdmission(t, variant.body, limit, false)
					requireContextEstimateAdmission(t, variant.body, limit-1, true)
				})
			}
		})
	}
}

// TestOpenAIContextEstimateRegressionImageMaskTransport 将遮罩作为未计量媒体处理；
// 图片地址、文件引用或 Base64 的长度不能改变本轮可见输入限额。
func TestOpenAIContextEstimateRegressionImageMaskTransport(t *testing.T) {
	for _, source := range []struct {
		name  string
		field string
		short string
		long  string
	}{
		{"data_url", "image_url", "data:image/png;base64,aB3+", "data:image/png;base64," + strings.Repeat("aB3+", 512)},
		{"url", "image_url", "https://example.test/mask.png", "https://example.test/" + strings.Repeat("mask-segment/", 128) + "mask.png"},
		{"file_id", "file_id", "file-mask", "file-" + strings.Repeat("mask", 512)},
	} {
		t.Run(source.name, func(t *testing.T) {
			bodyFor := func(location, input string) []byte {
				body, err := json.Marshal(map[string]any{
					"model": "gpt-6-astra",
					"input": input,
					"tools": []any{map[string]any{
						"type":             "image_generation",
						"quality":          "auto",
						"input_image_mask": map[string]string{source.field: location},
					}},
				})
				require.NoError(t, err)
				return body
			}
			shortBody := bodyFor(source.short, "edit")
			longBody := bodyFor(source.long, "edit")
			shortEstimate := contextEstimateRegression(t, shortBody)
			longEstimate := contextEstimateRegression(t, longBody)
			require.Equal(t, 1, shortEstimate.MediaItems)
			require.Equal(t, shortEstimate, longEstimate, "同一媒体字段的传输长度不应变成工具定义 token")
			require.Positive(t, longEstimate.ToolTokens, "图像工具的其余定义仍须计数")
			limit := shortEstimate.TextTokens + shortEstimate.ToolTokens + shortEstimate.FormatTokens
			requireContextEstimateAdmission(t, shortBody, limit, false)
			requireContextEstimateAdmission(t, longBody, limit, false)

			// 遮罩未计量不豁免普通正文，避免修复误拦后反而绕过可见内容限额。
			requireContextEstimateAdmission(t, bodyFor(source.long, strings.Repeat("hello ", 100)), limit, true)
		})
	}
}

// TestOpenAIContextEstimateRegressionFunctionImageURLSchema 保护普通函数 Schema 的业务字段；
// 属性名恰好是 image_url 时，其定义及描述仍属于可见输入，不能按媒体字段剔除。
func TestOpenAIContextEstimateRegressionFunctionImageURLSchema(t *testing.T) {
	bodyFor := func(description string) []byte {
		body, err := json.Marshal(map[string]any{
			"model": "gpt-6-astra",
			"input": "hello",
			"tools": []any{map[string]any{
				"type": "function",
				"name": "lookup",
				"parameters": map[string]any{
					"type": "object",
					"properties": map[string]any{
						"image_url": map[string]any{"type": "string", "description": description},
					},
				},
			}},
		})
		require.NoError(t, err)
		return body
	}
	shortBody := bodyFor("visible image address")
	longBody := bodyFor(strings.Repeat("visible image address ", 100))
	shortEstimate := contextEstimateRegression(t, shortBody)
	longEstimate := contextEstimateRegression(t, longBody)
	require.Zero(t, shortEstimate.MediaItems)
	require.Zero(t, longEstimate.MediaItems)
	require.Greater(t, longEstimate.ToolTokens, shortEstimate.ToolTokens+100)
	limit := shortEstimate.TextTokens + shortEstimate.ToolTokens + shortEstimate.FormatTokens
	requireContextEstimateAdmission(t, shortBody, limit, false)
	requireContextEstimateAdmission(t, longBody, limit, true)
}

// TestOpenAIContextEstimateRegressionHTTPBodyPreserved 从实际 HTTP 请求构造入口验证：
// 估算只处理副本，不重写出站的转义文本、图片遮罩或超出 float64 精度的整数。
func TestOpenAIContextEstimateRegressionHTTPBodyPreserved(t *testing.T) {
	body := []byte(`{
		"model": "gpt-6-astra",
		"input": "edit",
		"tools": [
			{"type":"function","name":"lookup","parameters":{"type":"object","properties":{"sequence":{"type":"integer","enum":[9007199254740993,123456789012345678901234567890123456789]},"label":{"type":"string","description":"\u4f60\u597d \u003c\u6807\u7b7e\u003e \u0026"}}}},
			{"type":"image_generation","input_image_mask":{"image_url":"data:image/png;base64,` + strings.Repeat("aB3+", 512) + `"}}
		]
	}`)
	before := append([]byte(nil), body...)
	svc := contextLimitTestService(256)
	account := contextLimitTestAccount()
	account.Credentials["base_url"] = "https://relay.example.test/v1"
	c, recorder := contextLimitTestContext("/v1/responses", 1)

	request, err := svc.buildUpstreamRequest(context.Background(), c, account, body, "test-only-key", false, "", false)
	require.NoError(t, err)
	require.NotNil(t, request)
	defer request.Body.Close()
	forwarded, err := io.ReadAll(request.Body)
	require.NoError(t, err)
	require.Equal(t, before, body, "准入不得修改调用方正文")
	require.Equal(t, before, forwarded, "本地规范化仅用于计数，实际出站保持原始字节")
	require.Equal(t, "9007199254740993", gjson.GetBytes(forwarded, "tools.0.parameters.properties.sequence.enum.0").Raw)
	require.Equal(t, "123456789012345678901234567890123456789", gjson.GetBytes(forwarded, "tools.0.parameters.properties.sequence.enum.1").Raw)
	require.Empty(t, recorder.Body.String())
	counter := svc.httpUpstream.(*contextCountTestUpstream)
	require.Empty(t, counter.bodies, "第三方账号不应调用官方计数端点")
	require.Empty(t, counter.generationBodies, "构造请求的回归不触发实际生成")
}

// contextEstimateRegression 同时检查估算结果和原始字段保真，防止删除媒体时误改调用方数据。
func contextEstimateRegression(t *testing.T, body []byte) openAIContextEstimate {
	t.Helper()
	var request map[string]json.RawMessage
	require.NoError(t, json.Unmarshal(body, &request))
	before, err := json.Marshal(request)
	require.NoError(t, err)
	estimate, err := estimateOpenAIContext(request, "gpt-6-astra")
	require.NoError(t, err)
	after, err := json.Marshal(request)
	require.NoError(t, err)
	require.Equal(t, before, after)
	return estimate
}

// requireContextEstimateAdmission 从 HTTP 准入出口校验同一估算在阈值两侧的协议行为。
func requireContextEstimateAdmission(t *testing.T, body []byte, limit int, reject bool) {
	t.Helper()
	svc := contextLimitTestService(limit)
	account := contextLimitTestAccount()
	account.Credentials["base_url"] = "https://relay.example.test/v1"
	c, recorder := contextLimitTestContext("/v1/responses", 1)
	err := svc.admitOpenAIHTTPContext(c, body, "gpt-6-astra", account)
	if reject {
		require.True(t, IsOpenAIContextLimitError(err), "%v", err)
		require.Equal(t, http.StatusBadRequest, recorder.Code)
		require.Equal(t, "context_length_exceeded", gjson.Get(recorder.Body.String(), "error.code").String())
	} else {
		require.NoError(t, err)
		require.False(t, c.Writer.Written())
		require.Empty(t, recorder.Body.String())
	}
	require.Empty(t, svc.httpUpstream.(*contextCountTestUpstream).bodies)
}
