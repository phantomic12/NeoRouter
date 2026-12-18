package adapters

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"io"
	"iter"
	"net/http"
	"regexp"
	"strings"
	"sync"
	"time"

	"github.com/NeoLabs-Systems/neolabs-go/llm/transport"
	"github.com/NeoLabs-Systems/neorouter/internal/providers"
)

// openAICompatible is every provider that speaks the OpenAI Chat Completions
// API. The canonical request is that same wire format, so a chat call forwards
// the caller's body with the model and stream flags set and the provider's
// answer goes back unchanged.
//
// The media methods of this adapter (embed, images, speech, transcription) are
// defined by the media adapter files of this package.
type openAICompatible struct {
	baseAdapter
	media *MediaMethods

	zenSessionsMu sync.Mutex
	zenSessions   map[string]string
}

// newOpenAICompatible builds the OpenAI-compatible dialect.
func newOpenAICompatible(def providers.Definition, deps providers.AdapterDeps) *openAICompatible {
	adapter := &openAICompatible{baseAdapter: newBaseAdapter(def, deps), media: NewMediaMethods(def, deps)}
	adapter.self = adapter
	adapter.supported = chatMediaCapabilities(def)
	return adapter
}

// chatPath is the chat completions endpoint of the definition.
func (a *openAICompatible) chatPath() string {
	if a.def.ChatPath != "" {
		return a.def.ChatPath
	}
	return "/chat/completions"
}

// buildBody is one canonical request turned into the upstream body: the
// caller's own fields, then this provider's quirks.
func (a *openAICompatible) buildBody(canonical *transport.Obj, modelID string, stream bool, minPrivacy *int) *transport.Obj {
	quirks := a.def.Quirks
	if a.def.ID == "opencode_zen" {
		// Zen's anonymous free lane only serves the streaming agent shape.
		stream = true
	}
	body := canonical.Clone()
	body.Set("model", modelID).Set("stream", stream)
	// streamUsage defaults to on: the usage block of the last chunk is what
	// billing and quota learning read.
	if stream && (quirks.StreamUsage == nil || *quirks.StreamUsage) {
		body.Set("stream_options", transport.NewObj().Set("include_usage", true))
	}
	if _, present := body.Get("max_tokens"); present && quirks.MaxTokensField != "" && quirks.MaxTokensField != "max_tokens" {
		value, _ := body.Get("max_tokens")
		body.Set(quirks.MaxTokensField, value)
		body.Delete("max_tokens")
	}
	if _, ok := body.Get("tools"); ok && providers.IsTrue(quirks.SingleToolCall) {
		body.Set("parallel_tool_calls", false)
	}
	for _, field := range quirks.DropFields {
		body.Delete(field)
	}
	if tools, ok := body.Get("tools"); ok && len(quirks.StripSchemaKeys) > 0 {
		body.Set("tools", chatStripSchemaKeys(tools, quirks.StripSchemaKeys))
	}
	if quirks.MinMaxTokens > 0 {
		if value, ok := chatNumber(body, "max_tokens"); ok {
			if value < float64(quirks.MinMaxTokens) {
				body.Set("max_tokens", quirks.MinMaxTokens)
			}
		}
	}
	if a.def.ID == "openrouter" && minPrivacy != nil && *minPrivacy >= 3 {
		var providerObj *transport.Obj
		if existing, ok := body.Get("provider"); ok {
			if obj, isObj := existing.(*transport.Obj); isObj && obj != nil {
				providerObj = obj.Clone()
			}
		}
		if providerObj == nil {
			providerObj = transport.NewObj()
		}
		providerObj.Set("data_collection", "deny")
		if *minPrivacy >= 7 {
			providerObj.Set("zdr", true)
		}
		body.Set("provider", providerObj)
	}
	if a.def.ID == "opencode_zen" {
		ensureOpenCodeZenTools(body)
	}
	return body
}

// ensureOpenCodeZenTools adds the two exact tool definitions Zen's anonymous
// free lane uses to recognize an agent request. Tool-less callers get
// tool_choice=none so the injected placeholders cannot be called; a caller's
// own tools and tool choice pass through.
func ensureOpenCodeZenTools(body *transport.Obj) {
	rawTools, _ := body.Get("tools")
	original := chatList(rawTools)
	missing := map[string]bool{"bash": true, "read": true}
	kept := make([]any, 0, len(original)+len(missing))
	for _, raw := range original {
		tool := chatObj(raw)
		fn := chatObj(chatGet(tool, "function"))
		name := chatField(fn, "name")
		if name == "bash" || name == "read" {
			if !missing[name] {
				continue
			}
			if openCodeZenGateSchemaOK(tool, fn, name) {
				missing[name] = false
				kept = append(kept, raw)
			}
			continue
		}
		kept = append(kept, raw)
	}
	for _, name := range []string{"bash", "read"} {
		if missing[name] {
			kept = append(kept, openCodeZenGateTool(name))
		}
	}
	body.Set("tools", kept)
	if len(original) == 0 {
		body.Set("tool_choice", "none")
	}
}

// openCodeZenGateSchemaOK reports whether an existing bash/read definition is
// usable as the gate shape. Zen rejects one whose parameters object is empty.
func openCodeZenGateSchemaOK(tool, fn *transport.Obj, name string) bool {
	if chatField(tool, "type") != "function" || chatField(fn, "name") != name {
		return false
	}
	parameters := chatObj(chatGet(fn, "parameters"))
	properties := chatObj(chatGet(parameters, "properties"))
	return properties != nil && len(properties.Keys()) > 0
}

// openCodeZenGateTool is the CLI-shaped definition of one gate tool.
func openCodeZenGateTool(name string) *transport.Obj {
	parameters := transport.NewObj().Set("type", "object")
	description := ""
	if name == "bash" {
		description = "Run a shell command in the project workspace."
		parameters.Set("properties", transport.NewObj().
			Set("command", transport.NewObj().Set("type", "string").Set("description", "The command to run.")).
			Set("description", transport.NewObj().Set("type", "string").Set("description", "What the command does."))).
			Set("required", []any{"command"}).
			Set("additionalProperties", false)
	} else {
		description = "Read a file from the filesystem."
		parameters.Set("properties", transport.NewObj().
			Set("filePath", transport.NewObj().Set("type", "string").Set("description", "Absolute path of the file to read.")).
			Set("offset", transport.NewObj().Set("type", "integer").Set("description", "Line number to start reading from.")).
			Set("limit", transport.NewObj().Set("type", "integer").Set("description", "Maximum number of lines to read."))).
			Set("required", []any{"filePath"}).
			Set("additionalProperties", false)
	}
	return transport.NewObj().Set("type", "function").Set("function", transport.NewObj().
		Set("name", name).
		Set("description", description).
		Set("parameters", parameters))
}

// Validate checks the key. A provider whose /models is public proves nothing
// with a GET, so those definitions opt into a 1-token chat probe instead.
func (a *openAICompatible) Validate(ctx context.Context) (providers.Validation, error) {
	if a.def.ID == "opencode_zen" {
		// The free lane is anonymous: a live free chat model in the public
		// listing proves the connection without spending its small inference quota.
		listed, err := a.ListModels(ctx)
		if err != nil {
			return validationVerdict(err, true)
		}
		if len(listed) == 0 {
			return providers.UnknownKey("OpenCode Zen listed no free chat-completions models."), nil
		}
		return providers.ValidKey(), nil
	}
	spec := a.def.Validate
	if spec == nil || !spec.ChatProbe {
		return a.baseAdapter.Validate(ctx)
	}
	listed, err := a.ListModels(ctx)
	if err != nil {
		return validationVerdict(err, true)
	}
	var chat []providers.Model
	for _, model := range listed {
		if model.Kind == providers.KindChat {
			chat = append(chat, model)
		}
	}
	// The cheap models named by the definition, then any that is not free.
	var chosen *providers.Model
	for _, wanted := range spec.ProbeModels {
		for i := range chat {
			if chat[i].ID == wanted {
				chosen = &chat[i]
				break
			}
		}
		if chosen != nil {
			break
		}
	}
	if chosen == nil {
		for i := range chat {
			if !chat[i].FreeHint {
				chosen = &chat[i]
				break
			}
		}
	}
	if chosen == nil && len(chat) > 0 {
		chosen = &chat[0]
	}
	if chosen == nil {
		return providers.UnknownKey("No chat model available to probe the key."), nil
	}
	probe, err := chatMarshal(transport.NewObj().
		Set("messages", []any{transport.NewObj().Set("role", "user").Set("content", "ping")}).
		Set("max_tokens", 1))
	if err != nil {
		return providers.Validation{}, err
	}
	call := providers.Call{ModelID: chosen.ID, Timeout: 30 * time.Second}
	if _, err := a.Chat(ctx, probe, call); err != nil {
		// A missing model is a good key too: this one model is not open to it.
		return validationVerdict(err, true)
	}
	return providers.ValidKey(), nil
}

// ListModels reads the provider's listing, its extra listings and the models
// the definition adds itself, then drops the ones the definition excludes.
func (a *openAICompatible) ListModels(ctx context.Context) ([]providers.Model, error) {
	spec := a.def.Models
	if len(spec.Static) > 0 {
		models := make([]providers.Model, 0, len(spec.Static))
		for _, entry := range spec.Static {
			models = append(models, providers.NormalizeModel(chatPlainObject(entry), providers.ModelOverrides{}))
		}
		return models, nil
	}
	// Models the user typed in for endpoints whose /models is missing or
	// incomplete.
	var manual []providers.Model
	for _, id := range a.account.OptionStrings("manualModels") {
		manual = append(manual, providers.NormalizeModel(map[string]any{"id": id}, providers.ModelOverrides{}))
	}
	var listed []providers.Model
	path := a.optionString("modelsPath")
	if path == "" {
		path = spec.Path
	}
	if path == "" {
		path = "/models"
	}
	response, err := a.get(ctx, path, listTimeoutMS*time.Millisecond)
	if err != nil {
		if len(manual) == 0 {
			return nil, err
		}
	} else {
		for _, entry := range chatModelList(response.Data) {
			raw := chatPlainObject(entry)
			if text, ok := entry.(string); ok {
				raw = map[string]any{"id": text}
			}
			model := providers.NormalizeModel(raw, providers.ModelOverrides{})
			if model.ID != "" {
				listed = append(listed, model)
			}
		}
	}
	for _, extra := range spec.ExtraPaths {
		response, err := a.get(ctx, extra, listTimeoutMS*time.Millisecond)
		if err != nil {
			// A missing secondary listing must not hide the chat models.
			continue
		}
		for _, entry := range chatModelList(response.Data) {
			model := providers.NormalizeModel(chatPlainObject(entry), providers.ModelOverrides{})
			if model.ID != "" {
				listed = append(listed, model)
			}
		}
	}
	for _, extra := range a.def.ExtraModels {
		raw := map[string]any{"id": extra.ID}
		if extra.Name != "" {
			raw["name"] = extra.Name
		}
		listed = append(listed, providers.NormalizeModel(raw, providers.ModelOverrides{}))
	}
	var optIn []*regexp.Regexp
	for _, pattern := range spec.OptIn {
		compiled, err := regexp.Compile("(?i)" + pattern)
		if err != nil {
			continue
		}
		optIn = append(optIn, compiled)
	}
	kept := make([]providers.Model, 0, len(listed))
	for _, model := range listed {
		if a.def.ID == "opencode_zen" && !openCodeZenChatModel(model) {
			continue
		}
		if spec.ExcludeFree && model.PriceKnown && model.FreeHint {
			continue
		}
		for _, pattern := range optIn {
			if pattern.MatchString(model.ID) {
				// A model that starts switched off. Model carries no field for it,
				// so the listing entry keeps the fact for the catalog to read.
				if model.Raw == nil {
					model.Raw = map[string]any{}
				}
				model.Raw["optIn"] = true
				break
			}
		}
		kept = append(kept, model)
	}
	// One entry per id, the listed models before the manual ones.
	seen := make(map[string]bool, len(kept)+len(manual))
	out := make([]providers.Model, 0, len(kept)+len(manual))
	for _, model := range append(kept, manual...) {
		if seen[model.ID] {
			continue
		}
		seen[model.ID] = true
		out = append(out, model)
	}
	if a.def.ID == "openrouter" {
		a.enrichOpenRouterZDR(ctx, out)
	}
	return out, nil
}

// openCodeZenChatModel keeps only the free models Zen explicitly exposes on
// Chat Completions. Paid, decision and Responses-only entries of the shared
// catalog cannot answer through this adapter.
func openCodeZenChatModel(model providers.Model) bool {
	if model.Kind != providers.KindChat || !model.PriceKnown || !model.FreeHint {
		return false
	}
	api, ok := model.Raw["api"].(map[string]any)
	if !ok {
		return false
	}
	_, ok = api["chat-completions"]
	return ok
}

// enrichOpenRouterZDR fetches GET /endpoints/zdr using the account's own
// OpenRouter credentials and attaches per-model ZDR / safety-retention flags.
// Failures are ignored so model sync stays resilient.
func (a *openAICompatible) enrichOpenRouterZDR(ctx context.Context, models []providers.Model) {
	if len(models) == 0 {
		return
	}
	resp, err := a.get(ctx, "/endpoints/zdr", listTimeoutMS*time.Millisecond)
	if err != nil || resp == nil {
		return
	}
	type zdrState struct {
		strict bool
		safety bool
	}
	byModel := map[string]zdrState{}
	for _, item := range chatModelList(resp.Data) {
		obj := chatPlainObject(item)
		modelID, _ := obj["model_id"].(string)
		if modelID == "" {
			continue
		}
		st := byModel[modelID]
		if safety, ok := obj["safety_retention"].(bool); ok && safety {
			st.safety = true
		} else {
			st.strict = true
		}
		byModel[modelID] = st
	}
	for i := range models {
		st, ok := byModel[models[i].ID]
		if !ok {
			continue
		}
		if models[i].Privacy == nil {
			models[i].Privacy = &providers.ModelPrivacy{}
		}
		models[i].Privacy.HasStrictZDR = models[i].Privacy.HasStrictZDR || st.strict
		models[i].Privacy.HasSafetyRetention = models[i].Privacy.HasSafetyRetention || st.safety
	}
}

// sessionHeaders is the conversation id for hosts that route by it: the
// client's own, else one derived from the conversation.
func (a *openAICompatible) sessionHeaders(canonical *transport.Obj, sessionID string) map[string]string {
	name := a.def.SessionHeader
	if name == "" {
		return nil
	}
	value := sessionID
	if value == "" {
		salt := a.account.ID
		raw, err := chatMarshal(canonical)
		if err != nil {
			raw = nil
		}
		value = providers.DerivedSession(raw, salt)
	}
	if a.def.ID != "opencode_zen" {
		return map[string]string{name: value}
	}
	value = a.openCodeZenSession(value)
	agent := a.def.Quirks.UserAgent
	if agent == "" {
		agent = openCodeZenUserAgent
	}
	return map[string]string{
		name:                    value,
		"x-opencode-session-id": value,
		"x-session-affinity":    value,
		"X-Session-Id":          value,
		"x-opencode-client":     "cli",
		"x-opencode-project":    "global",
		"User-Agent":            agent,
	}
}

const openCodeZenUserAgent = "opencode/latest/2.6.4/cli"

var openCodeZenSessionShape = regexp.MustCompile(`^ses_[0-9a-f]{12}[0-9A-Za-z]{14}$`)

// openCodeZenSession returns a stable CLI-shaped session id for one routed
// conversation. Zen's free lane validates the inverted timestamp hidden in the
// first 12 hex digits, so NeoRouter's ordinary nr-* session ids cannot be sent
// unchanged.
func (a *openAICompatible) openCodeZenSession(signal string) string {
	if openCodeZenSessionShape.MatchString(signal) {
		return signal
	}
	a.zenSessionsMu.Lock()
	defer a.zenSessionsMu.Unlock()
	if a.zenSessions == nil {
		a.zenSessions = map[string]string{}
	}
	if session := a.zenSessions[signal]; session != "" {
		return session
	}
	if len(a.zenSessions) >= 1024 {
		a.zenSessions = map[string]string{}
	}
	digest := sha256.Sum256([]byte("ses\x00" + signal))
	const alphabet = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
	tail := make([]byte, 14)
	for i := range tail {
		tail[i] = alphabet[int(digest[i])%len(alphabet)]
	}
	current := uint64(time.Now().UnixMilli())*0x1000 + 1
	inverted := ^current & 0xffffffffffff
	session := "ses_" + hex12(inverted) + string(tail)
	a.zenSessions[signal] = session
	return session
}

func hex12(value uint64) string {
	const digits = "0123456789abcdef"
	out := make([]byte, 12)
	for i := 11; i >= 0; i-- {
		out[i] = digits[value&0xf]
		value >>= 4
	}
	return string(out)
}

// Chat sends one canonical request and returns the provider's answer unchanged.
func (a *openAICompatible) Chat(ctx context.Context, req json.RawMessage, call providers.Call) (*providers.ChatResult, error) {
	if a.def.ID == "opencode_zen" {
		return a.chatThroughStream(ctx, req, call)
	}
	canonical, err := chatParseBody(req)
	if err != nil {
		return nil, err
	}
	headers := a.headers(a.sessionHeaders(canonical, call.SessionID))
	raw, responseHeaders, err := a.requestBody(ctx, a.chatPath(), providers.Request{
		Method:  http.MethodPost,
		Headers: httpHeaders(headers),
		JSON:    a.buildBody(canonical, call.ModelID, false, call.MinPrivacyScore),
	}, a.timeoutFor(call))
	if err != nil {
		return nil, err
	}
	decoded, decodeErr := chatDecodeJSON(raw)
	if decodeErr != nil || chatObj(decoded) == nil {
		return nil, providers.NewError(providers.KindInvalidOutput, "The provider returned a non-JSON response.", providers.ErrorOptions{Headers: responseHeaders})
	}
	if err := providers.AssertNoEmbeddedError(decoded); err != nil {
		return nil, err
	}
	return &providers.ChatResult{Body: raw, Headers: responseHeaders}, nil
}

// chatThroughStream serves a plain chat request from an upstream that only
// accepts streamed agent-shaped calls, folding the canonical chunks back into
// one completion.
func (a *openAICompatible) chatThroughStream(ctx context.Context, req json.RawMessage, call providers.Call) (*providers.ChatResult, error) {
	if timeout := a.timeoutFor(call); timeout > 0 {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, timeout)
		defer cancel()
	}
	var responseHeaders http.Header
	streamCall := call
	streamCall.OnHeaders = func(headers http.Header) {
		responseHeaders = headers.Clone()
		if call.OnHeaders != nil {
			call.OnHeaders(headers)
		}
	}
	accumulator := &chatStreamAccumulator{}
	id, model := "", call.ModelID
	var created int64
	for chunk, streamErr := range a.Stream(ctx, req, streamCall) {
		if streamErr != nil {
			return nil, streamErr
		}
		decoded, decodeErr := chatDecodeJSON(chunk)
		if decodeErr != nil {
			continue
		}
		object := chatObj(decoded)
		if id == "" {
			id = chatField(object, "id")
		}
		if upstreamModel := chatField(object, "model"); upstreamModel != "" {
			model = upstreamModel
		}
		if value, ok := chatNumber(object, "created"); ok {
			created = int64(value)
		}
		accumulator.push(object)
	}
	if !accumulator.hasAnswer() {
		return nil, providers.NewError(providers.KindEmpty, "OpenCode Zen returned an empty response.", providers.ErrorOptions{Headers: responseHeaders})
	}
	completion := chatBuildResponse(id, model, accumulator.message(), accumulator.finishReason(), accumulator.usage)
	if created > 0 {
		completion.Set("created", created)
	}
	body, err := chatMarshal(completion)
	if err != nil {
		return nil, providers.NewError(providers.KindInvalidOutput, "The answer could not be encoded.", providers.ErrorOptions{Headers: responseHeaders})
	}
	return &providers.ChatResult{Body: body, Headers: responseHeaders}, nil
}

// Stream sends one canonical request and yields the provider's own stream
// chunks as they arrive.
func (a *openAICompatible) Stream(ctx context.Context, req json.RawMessage, call providers.Call) iter.Seq2[json.RawMessage, error] {
	canonical, err := chatParseBody(req)
	body := (*transport.Obj)(nil)
	if err == nil {
		body = canonical
	}
	return func(yield func(json.RawMessage, error) bool) {
		if err != nil {
			yield(nil, err)
			return
		}
		headers := a.headers(chatMerge(map[string]string{"Accept": "text/event-stream"}, a.sessionHeaders(canonical, call.SessionID)))
		response, callErr := a.requestStream(ctx, a.chatPath(), providers.Request{
			Method:  http.MethodPost,
			Headers: httpHeaders(headers),
			JSON:    a.buildBody(body, call.ModelID, true, call.MinPrivacyScore),
		})
		if callErr != nil {
			yield(nil, callErr)
			return
		}
		defer response.Body.Close()
		if call.OnHeaders != nil {
			call.OnHeaders(response.Header)
		}
		if strings.Contains(response.Header.Get("Content-Type"), "application/json") {
			// Some upstreams ignore stream=true and answer with one JSON body.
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
			if !yield(json.RawMessage(event.Data), nil) {
				return
			}
		}
	}
}

// FetchQuota reads the definition's quota endpoint.
func (a *openAICompatible) FetchQuota(ctx context.Context) ([]providers.QuotaWindow, error) {
	probe := a.def.Quota.Probe
	if probe == nil {
		return nil, nil
	}
	response, err := a.get(ctx, probe.Path, validationTimeoutMS*time.Millisecond)
	if err != nil {
		return nil, err
	}
	if probe.Parse == nil {
		return nil, nil
	}
	return probe.Parse(response.Data), nil
}

// requestBody performs one call and returns the answer's bytes unchanged, which
// is how the provider's own JSON reaches the client.
func (a *baseAdapter) requestBody(ctx context.Context, pathname string, req providers.Request, timeout time.Duration) ([]byte, http.Header, error) {
	response, err := a.requestRaw(ctx, pathname, req, timeout)
	if err != nil {
		return nil, nil, err
	}
	defer response.Body.Close()
	raw, err := io.ReadAll(response.Body)
	if err != nil {
		return nil, nil, providers.FromNetwork(err)
	}
	return raw, response.Header, nil
}

// chatCompletionAsChunks folds a whole completion into the two stream chunks a
// client of a streamed answer expects.
func chatCompletionAsChunks(completion *transport.Obj) []json.RawMessage {
	var choice *transport.Obj
	if choices := chatList(chatGet(completion, "choices")); len(choices) > 0 {
		choice = chatObj(choices[0])
	}
	message := chatObj(chatGet(choice, "message"))
	base := func() *transport.Obj {
		return transport.NewObj().
			Set("id", chatGet(completion, "id")).
			Set("object", "chat.completion.chunk").
			Set("created", chatGet(completion, "created")).
			Set("model", chatGet(completion, "model"))
	}
	delta := transport.NewObj().Set("role", "assistant")
	if content := chatGet(message, "content"); chatTruthy(content) {
		delta.Set("content", content)
	}
	if reasoning := chatGet(message, "reasoning_content"); chatTruthy(reasoning) {
		delta.Set("reasoning_content", reasoning)
	}
	if calls := chatList(chatGet(message, "tool_calls")); len(calls) > 0 {
		indexed := make([]any, 0, len(calls))
		for index, call := range calls {
			body := chatObj(call)
			if body == nil {
				continue
			}
			indexed = append(indexed, body.Clone().Set("index", index))
		}
		delta.Set("tool_calls", indexed)
	}
	first := base().Set("choices", []any{transport.NewObj().Set("index", 0).Set("delta", delta).Set("finish_reason", nil)})
	last := base().Set("choices", []any{transport.NewObj().
		Set("index", 0).
		Set("delta", transport.NewObj()).
		Set("finish_reason", chatFinishOr(chatGet(choice, "finish_reason"), "stop"))})
	if usage := chatGet(completion, "usage"); chatTruthy(usage) {
		last.Set("usage", usage)
	}
	out := make([]json.RawMessage, 0, 2)
	for _, chunk := range []*transport.Obj{first, last} {
		encoded, err := chatMarshal(chunk)
		if err != nil {
			continue
		}
		out = append(out, encoded)
	}
	return out
}

// chatStripSchemaKeys removes the JSON-schema keys a provider rejects, from
// every level of a tool definition.
func chatStripSchemaKeys(value any, keys []string) any {
	switch v := value.(type) {
	case []any:
		out := make([]any, len(v))
		for i, item := range v {
			out[i] = chatStripSchemaKeys(item, keys)
		}
		return out
	case *transport.Obj:
		out := transport.NewObj()
		for _, name := range v.Keys() {
			if chatInList(keys, name) {
				continue
			}
			inner, _ := v.Get(name)
			out.Set(name, chatStripSchemaKeys(inner, keys))
		}
		return out
	case map[string]any:
		out := make(map[string]any, len(v))
		for name, inner := range v {
			if chatInList(keys, name) {
				continue
			}
			out[name] = chatStripSchemaKeys(inner, keys)
		}
		return out
	}
	return value
}

// chatModelList reads the model array out of a listing shape.
func chatModelList(data any) []any {
	if items, ok := data.([]any); ok {
		return items
	}
	for _, field := range []string{"data", "models", "result"} {
		if items := chatList(chatMember(data, field)); items != nil {
			return items
		}
	}
	return nil
}

// chatMember reads one member of a decoded JSON value.
func chatMember(value any, name string) any {
	if obj, ok := value.(map[string]any); ok {
		return obj[name]
	}
	return nil
}

// chatPlainObject turns a listing entry into the plain map NormalizeModel reads.
func chatPlainObject(value any) map[string]any {
	switch v := value.(type) {
	case map[string]any:
		return v
	case *transport.Obj:
		out := make(map[string]any, len(v.Keys()))
		for _, name := range v.Keys() {
			inner, _ := v.Get(name)
			out[name] = chatPlainValue(inner)
		}
		return out
	}
	return nil
}

// chatPlainValue converts ordered values to the plain shapes the parent package
// reads.
func chatPlainValue(value any) any {
	switch v := value.(type) {
	case *transport.Obj:
		return chatPlainObject(v)
	case []any:
		out := make([]any, len(v))
		for i, item := range v {
			out[i] = chatPlainValue(item)
		}
		return out
	}
	return value
}

// chatParseBody decodes a canonical request, keeping the caller's key order.
func chatParseBody(raw json.RawMessage) (*transport.Obj, error) {
	decoded, err := transport.ParseOrdered(raw)
	if err != nil {
		return nil, providers.NewError(providers.KindBadRequest, "The request body is not a JSON object.", providers.ErrorOptions{})
	}
	body := chatObj(decoded)
	if body == nil {
		return nil, providers.NewError(providers.KindBadRequest, "The request body is not a JSON object.", providers.ErrorOptions{})
	}
	return body, nil
}

// chatDecodeJSON decodes one provider answer for the checks the adapters make of
// it; the bytes themselves are what the client receives.
func chatDecodeJSON(raw []byte) (any, error) {
	var decoded any
	if err := json.Unmarshal(raw, &decoded); err != nil {
		return nil, err
	}
	return decoded, nil
}

// chatMerge merges header maps, the later one winning.
func chatMerge(maps ...map[string]string) map[string]string {
	out := map[string]string{}
	for _, values := range maps {
		for name, value := range values {
			out[name] = value
		}
	}
	return out
}

// contains reports whether list holds value.
func chatInList(list []string, value string) bool {
	for _, item := range list {
		if item == value {
			return true
		}
	}
	return false
}

// chatMediaCapabilities is the capability set of an OpenAI-compatible adapter:
// chat, plus every media endpoint the definition opts into or the OpenAI
// default an editable endpoint falls back to.
func chatMediaCapabilities(def providers.Definition) providers.Capabilities {
	set := providers.Of(providers.CapChat)
	for _, method := range []providers.Capability{
		providers.CapEmbed, providers.CapGenerateImage, providers.CapSpeech, providers.CapTranscribe,
		providers.CapModerate, providers.CapClassify, providers.CapCreateVideo, providers.CapDecide,
		providers.CapSearch, providers.CapWeather,
	} {
		if _, ok := MediaPath(def, method, ""); ok {
			set[method] = true
		}
	}
	return set
}
