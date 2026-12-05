package adapters

import (
	"context"
	"encoding/json"
	"net/http"
	"strings"
	"testing"

	"github.com/NeoLabs-Systems/neorouter/internal/providers"
)

// The WorkBuddy cases: the three-way key, the stream it insists on, the ids it
// counts a send by, and the product config the model list comes from.

const workBuddyTestKey = "ck_test01.workbuddytestsecret"

// workBuddyFake answers the chat and the product config the way the host does.
func workBuddyFake(t *testing.T) *chatProvider {
	t.Helper()
	return newChatProvider(t, func(w http.ResponseWriter, r *http.Request, call chatCall) {
		switch r.URL.Path {
		case "/v2/chat/completions":
			chatSSE(w, []string{
				`{"id":"c1","object":"chat.completion.chunk","created":1,"model":"hy4flash-free","choices":[{"index":0,"delta":{"role":"assistant","content":"","tool_calls":[]},"finish_reason":null}]}`,
				`{"id":"c1","object":"chat.completion.chunk","created":1,"model":"hy4flash-free","choices":[{"index":0,"delta":{"content":"hi there"},"finish_reason":null}]}`,
				`{"id":"c1","object":"chat.completion.chunk","created":1,"model":"hy4flash-free","choices":[{"index":0,"delta":{"tool_calls":[]},"finish_reason":"stop"}]}`,
				`{"id":"c1","object":"chat.completion.chunk","created":1,"model":"hy4flash-free","choices":[],"usage":{"prompt_tokens":12,"completion_tokens":6,"total_tokens":18}}`,
			}, true)
		case "/v3/config":
			chatJSON(w, http.StatusOK, `{"code":0,"data":{"agents":[{"name":"cli","models":["hy4flash-free","gpt-6-luna"]}],`+
				`"modelTiers":[{"name":"gpt-pro-only","accessMode":"paywall","enabled":true,"modelIds":["gpt-6-luna"]}],`+
				`"models":[`+
				`{"id":"hy4flash-free","name":"HY4 Flash (free)","credits":"x0.00","maxInputTokens":200000,"maxOutputTokens":64000,"supportsImages":true,"supportsToolCall":true,"supportsReasoning":false},`+
				`{"id":"gpt-6-luna","name":"GPT-6 Luna","credits":"x0.07","maxInputTokens":400000,"maxOutputTokens":128000,"supportsImages":false,"supportsToolCall":true,"supportsReasoning":true},`+
				`{"id":"hy-image-3.5","name":"HY Image 3.5","credits":"x2.00","tags":["text-to-image"]}]}}`)
		default:
			chatJSON(w, http.StatusNotFound, `{"error_msg":"404 Route Not Found"}`)
		}
	})
}

// workBuddyAdapter is the definition's adapter pointed at a fake host.
func workBuddyAdapter(t *testing.T, baseURL string) *workBuddy {
	t.Helper()
	return newWorkBuddy(chatDefinition(t, "workbuddy"), chatDeps{baseURL: baseURL + "/v2", secret: workBuddyTestKey}.deps())
}

func TestWorkBuddySendsTheKeyThreeWays(t *testing.T) {
	upstream := workBuddyFake(t)
	adapter := workBuddyAdapter(t, upstream.url())
	request := chatRequest(t, `{"model":"ignored","max_completion_tokens":64,"messages":[{"role":"developer","content":"be brief"},{"role":"user","content":"hi"}]}`)

	result, err := adapter.Chat(context.Background(), request, providers.Call{ModelID: "hy4flash-free", SessionID: "conv-1"})
	if err != nil {
		t.Fatalf("chat: %v", err)
	}
	call := upstream.last(t)
	if call.path != "/v2/chat/completions" {
		t.Errorf("path = %q", call.path)
	}
	if got := call.headers.Get("X-API-Key"); got != workBuddyTestKey {
		t.Errorf("X-API-Key = %q", got)
	}
	if got := call.headers.Get("Authorization"); got != "Bearer "+workBuddyTestKey {
		t.Errorf("authorization = %q", got)
	}
	tail := workBuddyTestKey[len(workBuddyTestKey)-8:]
	if got := call.headers.Get("X-User-Id"); got != "anonymous_"+tail {
		t.Errorf("X-User-Id = %q, want anonymous_%s", got, tail)
	}
	if got := call.headers.Get("X-Domain"); !strings.Contains(got, "127.0.0.1") {
		t.Errorf("X-Domain = %q, want the chat host", got)
	}
	if got := call.headers.Get("X-Product"); got != "SaaS" {
		t.Errorf("X-Product = %q", got)
	}
	if got := call.headers.Get("X-Conversation-Id"); got != "conv-1" {
		t.Errorf("X-Conversation-ID = %q, want the session", got)
	}
	if got := call.headers.Get("X-Conversation-Request-Id"); got == "" {
		t.Error("X-Conversation-Request-ID is missing")
	}
	if got := call.headers.Get("X-Request-Id"); got == "" {
		t.Error("X-Request-ID is missing")
	}
	if got := call.headers.Get("User-Agent"); !strings.HasPrefix(got, "WorkBuddy/") {
		t.Errorf("user agent = %q", got)
	}
	// The stream flag is always on: the host refuses a chat that does not stream.
	if call.body["stream"] != true {
		t.Errorf("stream = %v", call.body["stream"])
	}
	// max_completion_tokens is sent as max_tokens.
	if got := call.body["max_tokens"]; got != float64(64) {
		t.Errorf("max_tokens = %v", got)
	}
	if _, ok := call.body["max_completion_tokens"]; ok {
		t.Error("max_completion_tokens was forwarded")
	}
	messages := chatList(call.body["messages"])
	if len(messages) != 2 {
		t.Fatalf("messages = %v", messages)
	}
	if role := chatField(chatObj(messages[0]), "role"); role != "system" {
		t.Errorf("first role = %q, want the developer message as system", role)
	}
	// The answer is folded back into one completion.
	answer := decodedChatResult(t, result.Body)
	if got := chatPath(t, answer, "choices").([]any)[0].(map[string]any)["message"].(map[string]any)["content"]; got != "hi there" {
		t.Errorf("content = %v", got)
	}
	if got := chatNumberAt(t, chatPath(t, answer, "usage", "total_tokens")); got != 18 {
		t.Errorf("total tokens = %v", got)
	}
}

func TestWorkBuddyAddsTheSystemMessageTheClientAdds(t *testing.T) {
	upstream := workBuddyFake(t)
	adapter := workBuddyAdapter(t, upstream.url())
	request := chatRequest(t, `{"model":"ignored","messages":[{"role":"user","content":"hi"}]}`)

	if _, err := adapter.Chat(context.Background(), request, providers.Call{ModelID: "hy4flash-free"}); err != nil {
		t.Fatalf("chat: %v", err)
	}
	messages := chatList(upstream.last(t).body["messages"])
	if len(messages) != 2 {
		t.Fatalf("messages = %v", messages)
	}
	if role := chatField(chatObj(messages[0]), "role"); role != "system" {
		t.Errorf("first role = %q, want an added system message", role)
	}
	if role := chatField(chatObj(messages[1]), "role"); role != "user" {
		t.Errorf("second role = %q", role)
	}
}

func TestWorkBuddyStreamDropsTheEmptyToolCalls(t *testing.T) {
	upstream := workBuddyFake(t)
	adapter := workBuddyAdapter(t, upstream.url())
	request := chatRequest(t, `{"model":"ignored","messages":[{"role":"user","content":"hi"}]}`)

	chunks := chatChunks(t, func(yield func(json.RawMessage, error) bool) {
		adapter.Stream(context.Background(), request, providers.Call{ModelID: "hy4flash-free"})(yield)
	})
	if len(chunks) != 4 {
		t.Fatalf("chunks = %d", len(chunks))
	}
	first := chatObj(chatGet(chatObj(chatList(chunks[0]["choices"])[0]), "delta"))
	if _, ok := first.Get("tool_calls"); ok {
		t.Error("the empty tool_calls list was forwarded")
	}
	if got := chatField(chatObj(chatList(chunks[1]["choices"])[0]), "finish_reason"); got != "" {
		t.Errorf("finish_reason = %q, want null on a content delta", got)
	}
	second := chatObj(chatGet(chatObj(chatList(chunks[1]["choices"])[0]), "delta"))
	if got := chatField(second, "content"); got != "hi there" {
		t.Errorf("content = %q", got)
	}
}

func TestWorkBuddyListsTheCliAgentsModels(t *testing.T) {
	upstream := workBuddyFake(t)
	adapter := workBuddyAdapter(t, upstream.url())

	models, err := adapter.ListModels(context.Background())
	if err != nil {
		t.Fatalf("list: %v", err)
	}
	if len(models) != 2 {
		t.Fatalf("models = %d, want the CLI agent's two", len(models))
	}
	byID := map[string]providers.Model{}
	for _, model := range models {
		byID[model.ID] = model
	}
	if _, ok := byID["hy-image-3.5"]; ok {
		t.Error("a model the CLI agent does not offer was listed")
	}
	free := byID["hy4flash-free"]
	if !free.FreeHint {
		t.Error("the x0.00 model is not free")
	}
	if free.ContextWindow == nil || *free.ContextWindow != 200000 {
		t.Errorf("context = %v", free.ContextWindow)
	}
	if free.MaxOutput == nil || *free.MaxOutput != 64000 {
		t.Errorf("max output = %v", free.MaxOutput)
	}
	if free.Vision == nil || !*free.Vision {
		t.Errorf("vision = %v", free.Vision)
	}
	if free.Tools == nil || !*free.Tools {
		t.Errorf("tools = %v", free.Tools)
	}
	gated := byID["gpt-6-luna"]
	if !gated.PaidOnly {
		t.Error("a paywalled tier's model is not marked paid")
	}
	if gated.Reasoning == nil || !*gated.Reasoning {
		t.Errorf("reasoning = %v", gated.Reasoning)
	}
}

func TestWorkBuddyValidateReadsTheAnswer(t *testing.T) {
	upstream := workBuddyFake(t)
	adapter := workBuddyAdapter(t, upstream.url())
	verdict, err := adapter.Validate(context.Background())
	if err != nil {
		t.Fatalf("validate: %v", err)
	}
	if verdict.Status != providers.ValidationHealthy {
		t.Fatalf("verdict = %v %v", verdict.Status, verdict.Message)
	}
	if got := upstream.last(t).body["model"]; got != workBuddyFreeModel {
		t.Errorf("probe model = %v", got)
	}

	refusing := newChatProvider(t, func(w http.ResponseWriter, r *http.Request, call chatCall) {
		chatJSON(w, http.StatusUnauthorized, `{"message":"invalid_secret"}`)
	})
	refused := workBuddyAdapter(t, refusing.url())
	verdict, err = refused.Validate(context.Background())
	if err != nil {
		t.Fatalf("validate: %v", err)
	}
	if verdict.Status != providers.ValidationInvalid {
		t.Fatalf("verdict = %v, want invalid", verdict.Status)
	}
}
