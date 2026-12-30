package handler

import (
	"fmt"
	"github.com/Wei-Shaw/sub2api/internal/service"
	coderws "github.com/coder/websocket"
	"github.com/stretchr/testify/require"
	"testing"
)

func TestOpenAIContextLimitDoesNotPenalizeAccount(t *testing.T) {
	refusal := &service.OpenAIContextLimitError{Code: "context_length_exceeded", Message: "input exceeds local limit"}
	require.False(t, shouldReportOpenAIWSProxyAccountFailure(refusal))
	require.False(t, shouldReportOpenAIWSProxyAccountFailure(fmt.Errorf("wrapped: %w", refusal)))
	require.False(t, shouldReportOpenAIWSProxyAccountFailure(service.NewOpenAIWSClientCloseError(coderws.StatusPolicyViolation, refusal.Code, refusal)))
	require.True(t, shouldReportOpenAIWSProxyAccountFailure(fmt.Errorf("upstream failed")))
}
