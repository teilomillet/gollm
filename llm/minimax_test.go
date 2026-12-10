package llm

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	"github.com/teilomillet/gollm/config"
	"github.com/teilomillet/gollm/providers"
	"github.com/teilomillet/gollm/utils"
)

type minimaxRoundTripper struct {
	t *testing.T
}

func (rt minimaxRoundTripper) RoundTrip(req *http.Request) (*http.Response, error) {
	rt.t.Helper()
	require.Equal(rt.t, http.MethodPost, req.Method)
	require.Equal(rt.t, "api.minimax.io", req.URL.Host)
	require.Equal(rt.t, "/v1/chat/completions", req.URL.Path)
	require.Equal(rt.t, "Bearer test-api-key", req.Header.Get("Authorization"))
	require.Equal(rt.t, "application/json", req.Header.Get("Content-Type"))

	body, err := io.ReadAll(req.Body)
	require.NoError(rt.t, err)
	var payload struct {
		Model    string `json:"model"`
		Messages []struct {
			Role    string `json:"role"`
			Content string `json:"content"`
		} `json:"messages"`
	}
	require.NoError(rt.t, json.Unmarshal(body, &payload))
	require.Equal(rt.t, providers.MiniMaxModelM31Flash, payload.Model)
	require.Equal(rt.t, []struct {
		Role    string `json:"role"`
		Content string `json:"content"`
	}{{Role: "user", Content: "ping"}}, payload.Messages)

	responseBody := `{"choices":[{"message":{"role":"assistant","content":"pong"}}]}`
	return &http.Response{
		StatusCode: http.StatusOK,
		Header:     make(http.Header),
		Body:       io.NopCloser(strings.NewReader(responseBody)),
		Request:    req,
	}, nil
}

func TestMiniMaxM31FlashGenerateUsesChatBoundary(t *testing.T) {
	cfg := config.NewConfig()
	cfg.Provider = "minimax"
	cfg.Model = providers.MiniMaxModelM31Flash
	cfg.APIKeys["minimax"] = "test-api-key"
	cfg.MaxRetries = 0
	cfg.RetryDelay = 0
	cfg.Timeout = time.Second

	internal, err := NewLLM(cfg, utils.NewLogger(utils.LogLevelError), providers.GetDefaultRegistry())
	require.NoError(t, err)
	impl := internal.(*LLMImpl)
	impl.client.Transport = minimaxRoundTripper{t: t}

	response, err := impl.Generate(context.Background(), &Prompt{Input: "ping"})
	require.NoError(t, err)
	require.Equal(t, "pong", response)
}

func TestMiniMaxM4MessagesAnswers(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var payload struct {
			Model  string `json:"model"`
			Stream bool   `json:"stream"`
		}
		if err := json.NewDecoder(r.Body).Decode(&payload); err != nil || payload.Model != providers.MiniMaxModelM4 {
			http.Error(w, "invalid model request", http.StatusBadRequest)
			return
		}
		if !payload.Stream {
			w.Header().Set("Content-Type", "application/json")
			io.WriteString(w, `{"content":[{"type":"thinking","thinking":"internal"},{"type":"text","text":"Hi "},{"type":"text","text":"there"}]}`)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		io.WriteString(w, `event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"internal"}}

event: content_block_delta
data: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Hi "}}

event: content_block_delta
data: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"there"}}

`)
	}))
	defer server.Close()
	for _, alias := range []string{"minimax-messages", "minimax-messages-cn"} {
		t.Run(alias, func(t *testing.T) {
			cfg := config.NewConfig()
			cfg.Provider, cfg.Model = alias, providers.MiniMaxModelM4
			cfg.APIKeys[alias] = "offline-test"
			client, err := NewLLM(cfg, utils.NewLogger(utils.LogLevelError), providers.GetDefaultRegistry())
			require.NoError(t, err)
			client.(*LLMImpl).Provider.(*providers.GenericProvider).SetEndpoint(server.URL)
			ctx := context.Background()
			prompt := &Prompt{Input: "ping"}
			t.Run("Generate", func(t *testing.T) {
				answer, err := client.Generate(ctx, prompt)
				require.NoError(t, err)
				require.Equal(t, "Hi there", answer)
			})
			t.Run("Stream", func(t *testing.T) {
				stream, err := client.Stream(ctx, prompt)
				require.NoError(t, err)
				defer stream.Close()
				var answer strings.Builder
				for {
					token, err := stream.Next(ctx)
					if err == io.EOF {
						break
					}
					require.NoError(t, err)
					answer.WriteString(token.Text)
				}
				require.Equal(t, "Hi there", answer.String())
			})
		})
	}
}
