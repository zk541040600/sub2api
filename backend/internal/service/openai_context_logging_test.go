package service

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/Wei-Shaw/sub2api/internal/pkg/logger"
	"github.com/stretchr/testify/require"
)

// TestOpenAIContextRejectionLogsVisibleAtInfo verifies the diagnostic contract
// at the default production level, including the distinction between estimates
// and exact counts; prompt text must never appear in either event.
func TestOpenAIContextRejectionLogsVisibleAtInfo(t *testing.T) {
	for _, source := range []string{"local_estimate", "upstream_exact"} {
		t.Run(source, func(t *testing.T) {
			sink, restore := captureStructuredLog(t)
			defer restore()
			require.NoError(t, logger.SetLevel("info"))

			svc := contextLimitTestService(100)
			c, _ := contextLimitTestContext("/v1/responses", 17)
			account := contextLimitTestAccount()
			body := []byte(`{"input":"log-private-prompt-sentinel"}`)
			if source == "local_estimate" {
				account = &Account{Platform: PlatformOpenAI, Type: AccountTypeOAuth}
				var err error
				body, err = json.Marshal(map[string]any{"input": strings.Repeat("log-private-prompt-sentinel ", 200)})
				require.NoError(t, err)
			} else {
				svc.httpUpstream.(*contextCountTestUpstream).count = func([]byte) int { return 101 }
			}
			err := svc.admitOpenAIHTTPContext(c, body, "gpt-6-astra", account)
			require.True(t, IsOpenAIContextLimitError(err))

			sink.mu.Lock()
			defer sink.mu.Unlock()
			require.Len(t, sink.events, 1, "one admission refusal should emit one diagnostic")
			event := sink.events[0]
			require.Equal(t, "info", event.Level)
			require.Equal(t, source, event.Fields["source"])
			require.Equal(t, true, event.Fields["rejected"])
			require.Equal(t, "gpt-6-astra", event.Fields["model"])
			require.EqualValues(t, 100, event.Fields["limit"])
			require.EqualValues(t, 17, event.Fields["api_key_id"])
			if source == "local_estimate" {
				require.Equal(t, "upstream_exact_count_unavailable", event.Fields["reason"])
				require.Equal(t, true, event.Fields["visible_input_over_limit"])
				require.Contains(t, event.Fields, "text_tokens")
				require.Contains(t, event.Fields, "tool_tokens")
				require.Contains(t, event.Fields, "format_tokens")
				require.Contains(t, event.Fields, "unmeasured_media_items")
			} else {
				require.EqualValues(t, 101, event.Fields["input_tokens"])
			}
			encoded, marshalErr := json.Marshal(event)
			require.NoError(t, marshalErr)
			require.NotContains(t, string(encoded), "log-private-prompt-sentinel")
		})
	}
}

// TestOpenAIContextAllowedEstimateStaysQuietAtInfo keeps routine unmeasured
// media diagnostics out of the default log stream while preserving admission.
func TestOpenAIContextAllowedEstimateStaysQuietAtInfo(t *testing.T) {
	sink, restore := captureStructuredLog(t)
	defer restore()
	require.NoError(t, logger.SetLevel("info"))

	svc := contextLimitTestService(100)
	c, _ := contextLimitTestContext("/v1/responses", 1)
	account := &Account{Platform: PlatformOpenAI, Type: AccountTypeOAuth}
	body := []byte(`{"input":[{"type":"input_image","image_url":"data:image/png;base64,log-private-media-sentinel"}]}`)
	require.NoError(t, svc.admitOpenAIHTTPContext(c, body, "gpt-6-astra", account))

	sink.mu.Lock()
	defer sink.mu.Unlock()
	require.Empty(t, sink.events, "allowed estimates must not create per-request INFO noise")
}
