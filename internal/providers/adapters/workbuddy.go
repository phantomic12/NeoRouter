package adapters

import (
	"context"
	"encoding/json"
	"io"
	"iter"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"time"

	"github.com/google/uuid"

	"github.com/NeoLabs-Systems/neolabs-go/llm/transport"
	"github.com/NeoLabs-Systems/neorouter/internal/providers"
)

// workBuddy is providers/adapters/workbuddy.js: Tencent's WorkBuddy, the agent
// product of the CodeBuddy family, answered through the `ck_…` API key its
// client makes.
//
// It is OpenAI Chat Completions with four differences that matter:
//
//   - The key travels three ways at once: `Authorization: Bearer`, `X-API-Key`,
//     and an `X-User-Id` of `anonymous_` plus the key's last eight characters.
//   - The host only answers a chat that streams. Chat therefore asks for the
//     stream and folds it back into one completion, so a client that asked for a
//     whole answer still gets one.
//   - Every chat carries the desktop client's identity and per-send ids. Without
//     them the request is counted under no client and refused (11128); the
//     conversation id is what ties the turns of one chat together.
//   - A chat whose first message is not a system message is refused on the China
//     build, so one is added when the caller gave none.
//
// The model listing is the product config (`GET /v3/config`), not a `/models`
// endpoint: it names the CLI agent's models with their context window, output
// limit and image input, which is the list the desktop client offers.
type workBuddy struct {
	openAICompatible
}

// workBuddyFreeModel is the model a key check probes: free in the config, so a
// validation spends nothing.
const workBuddyFreeModel = "hy4flash-free"

// workBuddySystem is the default system message, the one WorkBuddy's own client
// puts in front of a chat that has none.
const workBuddySystem = "You are WorkBuddy, a helpful AI assistant."

// newWorkBuddy builds the WorkBuddy dialect.
func newWorkBuddy(def providers.Definition, deps providers.AdapterDeps) *workBuddy {
	adapter := &workBuddy{openAICompatible: openAICompatible{baseAdapter: newBaseAdapter(def, deps)}}
	adapter.self = adapter
	adapter.auth = adapter.authHeaders
	adapter.supported = providers.Of(providers.CapChat)
	return adapter
}

// authHeaders is the key sent the three ways WorkBuddy's own CLI sends it.
func (a *workBuddy) authHeaders() map[string]string {
	key := a.secret
	if key == "" {
		return nil
	}
	tail := key
	if len(tail) > 8 {
		tail = tail[len(tail)-8:]
	}
	return map[string]string{
		"Authorization": "Bearer " + key,
		"X-API-Key":     key,
		"X-User-Id":     "anonymous_" + tail,
	}
}

// headers are the definition's headers with the chat host added: WorkBuddy
// routes on `X-Domain`, which is the host the account is configured for.
func (a *workBuddy) headers(extra map[string]string) map[string]string {
	headers := a.openAICompatible.headers(extra)
	if parsed, err := url.Parse(a.baseURL); err == nil && parsed.Host != "" {
		headers["X-Domain"] = parsed.Host
	}
	return headers
}

// callHeaders are the ids of one send. WorkBuddy counts a send by
// `X-Conversation-Request-ID`, so every call gets fresh ids while the
// conversation id (the definition's sessionHeader) stays the same.
func (a *workBuddy) callHeaders() map[string]string {
	request := uuid.NewString()
	return map[string]string{
		"X-Conversation-Request-ID": request,
		"X-Conversation-Message-ID": uuid.NewString(),
		"X-Request-ID":              request,
	}
}

// configURL is the product config on the account's host. The base URL carries
// the API version (`/v2`), while the config lives at the root.
func (a *workBuddy) configURL() string {
	parsed, err := url.Parse(a.baseURL)
	if err != nil || parsed.Host == "" {
		return a.baseURL + "/v3/config"
	}
	return parsed.Scheme + "://" + parsed.Host + "/v3/config"
}

// body is one canonical request turned into the upstream body: the OpenAI
// spellings WorkBuddy does not take are translated, the definition's quirks then
// apply, and the stream flag is always on.
func (a *workBuddy) body(canonical *transport.Obj, modelID string) *transport.Obj {
	translated := canonical.Clone()
	// WorkBuddy takes max_tokens; the newer OpenAI spelling is not forwarded.
	if value, ok := translated.Get("max_completion_tokens"); ok {
		if _, has := translated.Get("max_tokens"); !has {
			translated.Set("max_tokens", value)
		}
		translated.Delete("max_completion_tokens")
	}
	// `developer` messages are `system` messages, and an earlier turn's
	// reasoning goes back as `reasoning`, the field WorkBuddy reads.
	if messages, ok := translated.Get("messages"); ok {
		if list := chatList(messages); list != nil {
			translated.Set("messages", workBuddyMessages(list))
		}
	}
	// An object tool_choice is sent as the string form WorkBuddy takes.
	if choice, ok := translated.Get("tool_choice"); ok {
		if object := chatObj(choice); object != nil {
			translated.Set("tool_choice", workBuddyToolChoice(object))
		}
	}
	return a.openAICompatible.buildBody(translated, modelID, true, nil)
}

// workBuddyMessages rewrites the message list: developer becomes system, an
// assistant turn's reasoning_content becomes reasoning, and a chat that opens
// without a system message gets the client's default one.
func workBuddyMessages(list []any) []any {
	out := make([]any, 0, len(list)+1)
	for _, raw := range list {
		message := chatObj(raw)
		if message == nil {
			out = append(out, raw)
			continue
		}
		rewritten := message.Clone()
		if chatField(rewritten, "role") == "developer" {
			rewritten.Set("role", "system")
		}
		if chatField(rewritten, "role") == "assistant" {
			if reasoning, ok := rewritten.Get("reasoning_content"); ok {
				if _, has := rewritten.Get("reasoning"); !has {
					rewritten.Set("reasoning", reasoning)
				}
				rewritten.Delete("reasoning_content")
			}
		}
		out = append(out, rewritten)
	}
	if len(out) == 0 || chatField(chatObj(out[0]), "role") != "system" {
		out = append([]any{transport.NewObj().Set("role", "system").Set("content", workBuddySystem)}, out...)
	}
	return out
}

// workBuddyToolChoice reads the string form of a tool_choice object.
func workBuddyToolChoice(object *transport.Obj) any {
	if function := chatObj(chatGet(object, "function")); function != nil {
		if name := chatField(function, "name"); name != "" {
			return name
		}
	}
	if kind := chatField(object, "type"); kind != "" {
		return kind
	}
	return object
}

// ListModels reads the product config and returns the CLI agent's models.
func (a *workBuddy) ListModels(ctx context.Context) ([]providers.Model, error) {
	response, err := a.get(ctx, a.configURL(), listTimeoutMS*time.Millisecond)
	if err != nil {
		return nil, err
	}
	root := chatPlainObject(response.Data)
	config := chatPlainObject(root["data"])
	if config == nil {
		return nil, providers.NewError(providers.KindInvalidOutput, "WorkBuddy returned no product config.", providers.ErrorOptions{})
	}
	allowed := workBuddyAgentModels(config["agents"])
	gated := workBuddyPaywalledModels(config["modelTiers"])
	var models []providers.Model
	for _, entry := range chatList(config["models"]) {
		raw := chatPlainObject(entry)
		if raw == nil {
			continue
		}
		id, _ := raw["id"].(string)
		if id == "" {
			continue
		}
		if allowed != nil && !allowed[id] {
			continue
		}
		facts, overrides := workBuddyModelFacts(raw, gated[id])
		models = append(models, providers.NormalizeModel(facts, overrides))
	}
	return models, nil
}

// workBuddyModelFacts turns one config entry into the listing shape
// NormalizeModel reads, plus the kind the entry states in its own way.
func workBuddyModelFacts(raw map[string]any, gated bool) (map[string]any, providers.ModelOverrides) {
	id, _ := raw["id"].(string)
	name, _ := raw["name"].(string)
	if name == "" {
		name = id
	}
	facts := map[string]any{"id": id, "name": name}
	if value, ok := raw["maxInputTokens"]; ok && value != nil {
		facts["context_length"] = value
	}
	if value, ok := raw["maxOutputTokens"]; ok && value != nil {
		facts["max_output_tokens"] = value
	}
	if value, ok := raw["supportsImages"].(bool); ok {
		facts["supports_vision"] = value
	}
	if value, ok := raw["supportsToolCall"].(bool); ok {
		facts["supports_tools"] = value
	}
	if value, ok := raw["supportsReasoning"].(bool); ok {
		facts["capabilities"] = map[string]any{"reasoning": value}
	}
	if gated {
		facts["paid_only"] = true
	}
	// A `x0.00` credit factor is the config saying this model costs nothing.
	if credits, ok := raw["credits"].(string); ok && workBuddyCredits(credits) == 0 {
		facts["is_free"] = true
	}
	overrides := providers.ModelOverrides{}
	kind := workBuddyKind(raw)
	if kind != "" {
		overrides.Kind = &kind
	}
	return facts, overrides
}

// workBuddyKind is the kind an entry states: a media model says so with tags or
// with a generation block, and everything else is chat.
func workBuddyKind(raw map[string]any) string {
	if raw["videoGeneration"] != nil {
		return providers.KindVideo
	}
	for _, tag := range stringList(raw["tags"]) {
		switch strings.ToLower(tag) {
		case "text-to-image", "image-to-image":
			return providers.KindImage
		case "text-to-video", "image-to-video":
			return providers.KindVideo
		}
	}
	return ""
}

// workBuddyCredits reads a credit factor ("x0.29") as a number; an unreadable
// factor is -1, never zero.
func workBuddyCredits(value string) float64 {
	trimmed := strings.TrimPrefix(strings.ToLower(strings.TrimSpace(value)), "x")
	if trimmed == "" {
		return -1
	}
	number, err := strconv.ParseFloat(trimmed, 64)
	if err != nil {
		return -1
	}
	return number
}

// workBuddyAgentModels is the set of model ids the CLI agent offers, or nil when
// the config names no agent (then every listed model is offered).
func workBuddyAgentModels(value any) map[string]bool {
	for _, raw := range chatList(value) {
		agent := chatPlainObject(raw)
		if agent == nil {
			continue
		}
		if name, _ := agent["name"].(string); name != "cli" {
			continue
		}
		allowed := map[string]bool{}
		for _, id := range stringList(agent["models"]) {
			allowed[id] = true
		}
		return allowed
	}
	return nil
}

// workBuddyPaywalledModels is the set of models a plan tier gates behind a
// subscription.
func workBuddyPaywalledModels(value any) map[string]bool {
	gated := map[string]bool{}
	for _, raw := range chatList(value) {
		tier := chatPlainObject(raw)
		if tier == nil {
			continue
		}
		if mode, _ := tier["accessMode"].(string); mode != "paywall" {
			continue
		}
		if enabled, ok := tier["enabled"].(bool); ok && !enabled {
			continue
		}
		for _, id := range stringList(tier["modelIds"]) {
			gated[id] = true
		}
	}
	return gated
}

// Validate proves the key with a one-line chat, because the product config is
// public and a GET of it proves nothing. An empty answer still proves the key:
// the host only spends a reasoning model's budget on a good one.
func (a *workBuddy) Validate(ctx context.Context) (providers.Validation, error) {
	probe, err := chatMarshal(transport.NewObj().
		Set("messages", []any{
			transport.NewObj().Set("role", "system").Set("content", workBuddySystem),
			transport.NewObj().Set("role", "user").Set("content", "ping"),
		}).
		Set("max_tokens", 8))
	if err != nil {
		return providers.UnknownKey("The key could not be checked."), nil
	}
	model := workBuddyFreeModel
	if spec := a.def.Validate; spec != nil && len(spec.ProbeModels) > 0 {
		model = spec.ProbeModels[0]
	}
	_, err = a.Chat(ctx, probe, providers.Call{ModelID: model, Timeout: 60 * time.Second})
	if err == nil {
		return providers.ValidKey(), nil
	}
	switch providers.KindOf(err) {
	case providers.KindAuth:
		return providers.InvalidKey(err.Error()), nil
	case providers.KindEmpty, providers.KindTruncated, providers.KindNotFound,
		providers.KindRateLimit, providers.KindQuotaExhausted, providers.KindPayment:
		// The host took the key and answered; nothing about the key is wrong.
		return providers.ValidKey(), nil
	}
	return providers.UnknownKey(err.Error()), nil
}

// Chat asks for a stream and folds it into one completion, because WorkBuddy
// refuses a chat that does not stream.
func (a *workBuddy) Chat(ctx context.Context, req json.RawMessage, call providers.Call) (*providers.ChatResult, error) {
	accumulator := &chatStreamAccumulator{}
	for chunk, err := range a.Stream(ctx, req, call) {
		if err != nil {
			return nil, err
		}
		decoded, decodeErr := chatDecodeJSON(chunk)
		if decodeErr != nil {
			continue
		}
		accumulator.push(chatObj(decoded))
	}
	if !accumulator.hasAnswer() {
		return nil, providers.NewError(providers.KindEmpty, "WorkBuddy returned an empty response.", providers.ErrorOptions{})
	}
	completion := chatBuildResponse("", call.ModelID, accumulator.message(), accumulator.finishReason(), accumulator.usage)
	body, err := chatMarshal(completion)
	if err != nil {
		return nil, providers.NewError(providers.KindInvalidOutput, "The answer could not be encoded.", providers.ErrorOptions{})
	}
	return &providers.ChatResult{Body: body}, nil
}

// Stream sends one canonical request and yields WorkBuddy's chunks. The empty
// `tool_calls: []` WorkBuddy puts on every delta is removed: a client that reads
// a present tool_calls field as the end of the reasoning block would otherwise
// see one answer arrive in thousands of parts.
func (a *workBuddy) Stream(ctx context.Context, req json.RawMessage, call providers.Call) iter.Seq2[json.RawMessage, error] {
	canonical, parseErr := chatParseBody(req)
	return func(yield func(json.RawMessage, error) bool) {
		if parseErr != nil {
			yield(nil, parseErr)
			return
		}
		headers := a.headers(chatMerge(
			map[string]string{"Accept": "text/event-stream"},
			a.sessionHeaders(canonical, call.SessionID),
			a.callHeaders(),
		))
		response, err := a.requestRaw(ctx, a.chatPath(), providers.Request{
			Method:  http.MethodPost,
			Headers: httpHeaders(headers),
			JSON:    a.body(canonical, call.ModelID),
		}, a.timeoutFor(call))
		if err != nil {
			yield(nil, err)
			return
		}
		defer response.Body.Close()
		if call.OnHeaders != nil {
			call.OnHeaders(response.Header)
		}
		if strings.Contains(response.Header.Get("Content-Type"), "application/json") {
			// A refusal can arrive as one JSON body whatever stream was asked for.
			raw, readErr := io.ReadAll(response.Body)
			if readErr != nil {
				yield(nil, providers.FromNetwork(readErr))
				return
			}
			decoded, decodeErr := chatDecodeJSON(raw)
			if decodeErr != nil {
				yield(nil, providers.NewError(providers.KindInvalidOutput, "The provider returned a non-JSON response.", providers.ErrorOptions{}))
				return
			}
			if embedded := providers.AssertNoEmbeddedError(decoded); embedded != nil {
				yield(nil, embedded)
				return
			}
			for _, chunk := range chatCompletionAsChunks(chatObj(decoded)) {
				if !yield(chunk, nil) {
					return
				}
			}
			return
		}
		for event, streamErr := range providers.SSE(response.Body) {
			if streamErr != nil {
				yield(nil, streamErr)
				return
			}
			if event.Data == "[DONE]" {
				return
			}
			decoded, decodeErr := chatDecodeJSON([]byte(event.Data))
			if decodeErr != nil {
				continue
			}
			if embedded := providers.AssertNoEmbeddedError(decoded); embedded != nil {
				yield(nil, embedded)
				return
			}
			if !yield(workBuddyChunk(decoded, event.Data), nil) {
				return
			}
		}
	}
}

// workBuddyChunk removes the empty tool_calls list from one delta, and returns
// the provider's own bytes when there is nothing to remove.
func workBuddyChunk(decoded any, raw string) json.RawMessage {
	chunk := chatObj(decoded)
	if chunk == nil {
		return json.RawMessage(raw)
	}
	choices := chatList(chatGet(chunk, "choices"))
	changed := false
	for index, rawChoice := range choices {
		choice := chatObj(rawChoice)
		delta := chatObj(chatGet(choice, "delta"))
		if delta == nil {
			continue
		}
		value, ok := delta.Get("tool_calls")
		if !ok {
			continue
		}
		// An empty list arrives as an empty slice, so the length is the test.
		if calls, isList := value.([]any); isList && len(calls) == 0 {
			delta.Delete("tool_calls")
			// The decoded tree holds plain maps below the top level, so the
			// rewritten objects are written back into their parents.
			choice.Set("delta", delta)
			choices[index] = choice
			changed = true
		}
	}
	if !changed {
		return json.RawMessage(raw)
	}
	chunk.Set("choices", choices)
	encoded, err := chatMarshal(chunk)
	if err != nil {
		return json.RawMessage(raw)
	}
	return encoded
}
