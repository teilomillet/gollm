package providers

// NewLunomiProvider routes chat requests through Lunomi's OpenAI-compatible API.
// The model name is the exact ID returned by Lunomi's /v1/models endpoint.
func NewLunomiProvider(apiKey, model string, extraHeaders map[string]string) Provider {
	return NewGenericProvider(apiKey, model, "lunomi", extraHeaders)
}
