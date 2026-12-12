package providers

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestLunomiHeaderIsolation(t *testing.T) {
	headers := map[string]string{"azure_endpoint": "unused", "X-Test": "initial"}
	p := NewLunomiProvider("test-key", "test-model", headers)
	require.Equal(t, "unused", headers["azure_endpoint"])
	headers["X-Test"] = "changed"
	require.Equal(t, "initial", p.Headers()["X-Test"])
	require.NotContains(t, p.Headers(), "azure_endpoint")
	require.Equal(t, "https://api.lunomi.io/v1/chat/completions", p.Endpoint())
}

func TestLunomiChat(t *testing.T) {
	r := NewProviderRegistry("lunomi")
	for _, model := range []string{
		"deepseek-v4.1-flash-uncensored", "deepseek-v4.1-flash-uncensored-nothink",
		"qwen4-35b-a3b-uncensored", "qwen4-35b-a3b-uncensored-nothink",
	} {
		t.Run(model, func(t *testing.T) {
			p, err := r.Get("lunomi", "test-key", model, map[string]string{"X-Test": "one"})
			require.NoError(t, err)
			require.Equal(t, "lunomi", p.Name())
			require.Equal(t, "https://api.lunomi.io/v1/chat/completions", p.Endpoint())
			require.Equal(t, "Bearer test-key", p.Headers()["Authorization"])
			require.Equal(t, "one", p.Headers()["X-Test"])
			require.False(t, p.SupportsJSONSchema())
			opts := map[string]interface{}{"max_tokens": 96}
			body, err := p.PrepareRequest("Hello", opts)
			require.NoError(t, err)
			var req map[string]interface{}
			require.NoError(t, json.Unmarshal(body, &req))
			require.Equal(t, model, req["model"])
			require.Equal(t, float64(96), req["max_tokens"])
			require.NotContains(t, req, "stream")
			body, err = p.PrepareStreamRequest("Hello", opts)
			require.NoError(t, err)
			var streamed map[string]interface{}
			require.NoError(t, json.Unmarshal(body, &streamed))
			require.Equal(t, true, streamed["stream"])
			require.Equal(t, model, streamed["model"])
			require.Equal(t, float64(96), streamed["max_tokens"])
			require.NotContains(t, opts, "stream")
			reply, err := p.ParseResponse([]byte(`{"choices":[{"message":{"content":"hello"}}]}`))
			require.NoError(t, err)
			require.Equal(t, "hello", reply)
			delta, err := p.ParseStreamResponse([]byte(`data: {"choices":[{"delta":{"content":"hi"}}]}`))
			require.NoError(t, err)
			require.Equal(t, "hi", delta)
		})
	}
	_, err := NewProviderRegistry("groq").Get("lunomi", "test-key", "example", nil)
	require.Error(t, err)
}
