package config

import (
	"testing"

	"github.com/stretchr/testify/require"
)

func TestOpenAIContextLimitConfig(t *testing.T) {
	resetViperWithJWTSecret(t)
	cfg, err := Load()
	require.NoError(t, err)
	require.Equal(t, 500000, cfg.Gateway.OpenAISolInputTokenLimit)
	require.Equal(t, 272000, cfg.Gateway.OpenAIAstraInputTokenLimit)
	cfg.Gateway.OpenAISolInputTokenLimit = -1
	require.EqualError(t, cfg.Validate(), "gateway.openai_sol_input_token_limit must be non-negative")
	cfg.Gateway.OpenAISolInputTokenLimit = 0
	cfg.Gateway.OpenAIAstraInputTokenLimit = -1
	require.EqualError(t, cfg.Validate(), "gateway.openai_astra_input_token_limit must be non-negative")
	t.Setenv("GATEWAY_OPENAI_SOL_INPUT_TOKEN_LIMIT", "0")
	t.Setenv("GATEWAY_OPENAI_ASTRA_INPUT_TOKEN_LIMIT", "123")
	cfg, err = Load()
	require.NoError(t, err)
	require.Zero(t, cfg.Gateway.OpenAISolInputTokenLimit)
	require.Equal(t, 123, cfg.Gateway.OpenAIAstraInputTokenLimit)
}
