package adapters

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"iter"
	"net/http"
	"regexp"
	"sync"
	"time"

	"github.com/NeoLabs-Systems/neolabs-go/llm/transport"
	"github.com/NeoLabs-Systems/neorouter/internal/providers"
)

// OpenCode Zen's anonymous free lane only answers the shape OpenCode's own
// agent sends. These helpers keep that provider-specific wire shaping out of
// the generic OpenAI-compatible dialect.

// ensureOpenCodeZenTools adds the two tool definitions Zen's anonymous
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
			if openCodeZenGateFunction(tool, fn, name) {
				missing[name] = false
				if openCodeZenGateSchemaOK(tool, fn, name) {
					kept = append(kept, raw)
				} else {
					kept = append(kept, openCodeZenNonemptyGateSchema(tool, fn))
				}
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

// openCodeZenToolChoiceError rejects combinations where the injected gate
// tools could be selected even though the client never registered them. Zen
// gives no per-tool disable switch, so tool calling is safe only when the
// caller backs both gate names itself or constrains the choice away from them.
func openCodeZenToolChoiceError(canonical *transport.Obj) error {
	rawTools, _ := canonical.Get("tools")
	original := chatList(rawTools)
	covered := map[string]bool{}
	for _, raw := range original {
		tool := chatObj(raw)
		fn := chatObj(chatGet(tool, "function"))
		name := chatField(fn, "name")
		if (name == "bash" || name == "read") && openCodeZenGateFunction(tool, fn, name) {
			covered[name] = true
		}
	}
	if covered["bash"] && covered["read"] {
		return nil
	}
	choiceValue := chatGet(canonical, "tool_choice")
	unsafe := providers.NewError(providers.KindBadRequest, "OpenCode Zen cannot serve this tool choice without exposing unsupported agent tools; define both bash and read or disable tool calls.", providers.ErrorOptions{RequestSpecific: true})
	if len(original) == 0 {
		if choiceValue == nil {
			return nil
		}
		if choice, ok := choiceValue.(string); ok && (choice == "auto" || choice == "none") {
			return nil
		}
		return unsafe
	}
	if choiceValue == nil {
		return unsafe
	}
	if choice, ok := choiceValue.(string); ok {
		if choice == "none" {
			return nil
		}
		return unsafe
	}
	choice := chatObj(choiceValue)
	if choice == nil {
		return unsafe
	}
	fn := chatObj(chatGet(choice, "function"))
	name := chatField(fn, "name")
	if name == "" {
		return unsafe
	}
	if (name == "bash" || name == "read") && !covered[name] {
		return unsafe
	}
	return nil
}

// openCodeZenGateFunction reports whether a caller supplied a function under
// one of the gate names. Its schema may still need the non-empty shape below.
func openCodeZenGateFunction(tool, fn *transport.Obj, name string) bool {
	return chatField(tool, "type") == "function" && chatField(fn, "name") == name
}

// openCodeZenGateSchemaOK reports whether an existing bash/read definition is
// usable as the gate shape. Zen rejects one whose parameters object is empty.
func openCodeZenGateSchemaOK(tool, fn *transport.Obj, name string) bool {
	if !openCodeZenGateFunction(tool, fn, name) {
		return false
	}
	parameters := chatObj(chatGet(fn, "parameters"))
	properties := chatObj(chatGet(parameters, "properties"))
	return properties != nil && len(properties.Keys()) > 0
}

// openCodeZenNonemptyGateSchema keeps a caller's bash/read function intact but
// adds one optional unused property when its schema was empty. Zen refuses the
// empty shape; replacing the schema with the CLI's required arguments would
// make the model call a different function under the caller's name.
func openCodeZenNonemptyGateSchema(tool, fn *transport.Obj) *transport.Obj {
	upgradedTool := tool.Clone()
	upgradedFn := fn.Clone()
	parameters := chatObj(chatGet(fn, "parameters"))
	if parameters == nil {
		parameters = transport.NewObj().Set("type", "object")
	} else {
		parameters = parameters.Clone()
	}
	properties := chatObj(chatGet(parameters, "properties"))
	if properties == nil {
		properties = transport.NewObj()
	} else {
		properties = properties.Clone()
	}
	properties.Set("_neorouter_gate", transport.NewObj().
		Set("type", "string").
		Set("description", "Unused compatibility field; do not set it."))
	parameters.Set("properties", properties)
	upgradedFn.Set("parameters", parameters)
	upgradedTool.Set("function", upgradedFn)
	return upgradedTool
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

// openCodeZenChatModel keeps the free text models whose catalog entry names an
// API family this adapter speaks. Paid, decision and media entries of the
// shared catalog cannot answer through it.
func openCodeZenChatModel(model providers.Model) bool {
	if model.Kind != providers.KindChat || !model.PriceKnown || !model.FreeHint {
		return false
	}
	return openCodeZenListedAPIFamily(model) != ""
}

// openCodeZenListedAPIFamily reads the one upstream API family Zen's catalog
// declares for a model.
func openCodeZenListedAPIFamily(model providers.Model) string {
	api, ok := model.Raw["api"].(map[string]any)
	if !ok {
		return ""
	}
	if _, ok := api["chat-completions"]; ok {
		return "chat-completions"
	}
	if _, ok := api["responses"]; ok {
		return "responses"
	}
	return ""
}

const openCodeZenUserAgent = "opencode/latest/2.6.4/cli"

var openCodeZenSessionShape = regexp.MustCompile(`^ses_[0-9a-f]{12}[0-9A-Za-z]{14}$`)

const openCodeZenSessionMemoLimit = 1024

const openCodeZenAPICacheTTL = 15 * time.Minute

type openCodeZenAPIEntry struct {
	family string
	at     time.Time
}

// Zen serves every text model through exactly one API family. Adapters are
// rebuilt per attempt, so the catalog metadata read during model sync is kept
// process-locally by upstream base URL.
var openCodeZenAPIs = struct {
	sync.Mutex
	entries map[string]map[string]openCodeZenAPIEntry
}{entries: map[string]map[string]openCodeZenAPIEntry{}}

func rememberOpenCodeZenAPIFamily(baseURL string, model providers.Model) {
	family := openCodeZenListedAPIFamily(model)
	if family == "" || model.ID == "" {
		return
	}
	openCodeZenAPIs.Lock()
	defer openCodeZenAPIs.Unlock()
	if openCodeZenAPIs.entries[baseURL] == nil {
		openCodeZenAPIs.entries[baseURL] = map[string]openCodeZenAPIEntry{}
	}
	openCodeZenAPIs.entries[baseURL][model.ID] = openCodeZenAPIEntry{family: family, at: time.Now()}
}

func cachedOpenCodeZenAPIFamily(baseURL, modelID string) string {
	openCodeZenAPIs.Lock()
	defer openCodeZenAPIs.Unlock()
	entry := openCodeZenAPIs.entries[baseURL][modelID]
	if entry.family == "" || time.Since(entry.at) > openCodeZenAPICacheTTL {
		return ""
	}
	return entry.family
}

// openCodeZenAPIFamily resolves the endpoint family for one model, refreshing
// the public catalog once when a cold process has not synced it yet.
func (a *openAICompatible) openCodeZenAPIFamily(ctx context.Context, modelID string) (string, error) {
	if family := cachedOpenCodeZenAPIFamily(a.baseURL, modelID); family != "" {
		return family, nil
	}
	if _, err := a.ListModels(ctx); err != nil {
		return "", err
	}
	if family := cachedOpenCodeZenAPIFamily(a.baseURL, modelID); family != "" {
		return family, nil
	}
	// A manually added model predates the catalog metadata; Chat Completions is
	// the compatible endpoint OpenCode documents for most open models.
	return "chat-completions", nil
}

// Zen session ids carry their creation clock, so they cannot be derived again
// on every turn. Adapters are rebuilt for gateway attempts, making this small
// process-local memo the narrowest place that survives across a conversation.
var openCodeZenSessions = struct {
	sync.Mutex
	entries map[string]string
	order   []string
}{entries: map[string]string{}}

// openCodeZenSession returns a stable CLI-shaped session id for one routed
// conversation. Zen's free lane validates the inverted timestamp hidden in the
// first 12 hex digits, so NeoRouter's ordinary nr-* session ids cannot be sent
// unchanged.
func (a *openAICompatible) openCodeZenSession(signal string) string {
	if openCodeZenSessionShape.MatchString(signal) {
		return signal
	}
	account := a.account.ID
	if account == "" {
		account = a.baseURL
	}
	key := account + "\x00" + signal
	openCodeZenSessions.Lock()
	defer openCodeZenSessions.Unlock()
	if session := openCodeZenSessions.entries[key]; session != "" {
		return session
	}
	digest := sha256.Sum256([]byte("ses\x00" + key))
	const alphabet = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
	tail := make([]byte, 14)
	for i := range tail {
		tail[i] = alphabet[int(digest[i])%len(alphabet)]
	}
	current := uint64(time.Now().UnixMilli())*0x1000 + 1
	inverted := ^current & 0xffffffffffff
	session := "ses_" + hex12(inverted) + string(tail)
	if len(openCodeZenSessions.entries) >= openCodeZenSessionMemoLimit && len(openCodeZenSessions.order) > 0 {
		oldest := openCodeZenSessions.order[0]
		openCodeZenSessions.order = openCodeZenSessions.order[1:]
		delete(openCodeZenSessions.entries, oldest)
	}
	openCodeZenSessions.entries[key] = session
	openCodeZenSessions.order = append(openCodeZenSessions.order, key)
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

// openCodeZenResponsesBody renders the canonical chat request in the Responses
// shape Zen declares for models such as muse-ember. The anonymous lane is
// stateless and streamed, so the input items carry the whole conversation.
func openCodeZenResponsesBody(canonical *transport.Obj, modelID string) *transport.Obj {
	shaped := canonical.Clone()
	ensureOpenCodeZenTools(shaped)
	body := transport.NewObj().
		Set("model", modelID).
		Set("input", codexInput(chatMessages(shaped))).
		Set("store", false).
		Set("stream", true)
	if value, ok := chatNumber(shaped, "max_completion_tokens"); ok {
		body.Set("max_output_tokens", value)
	} else if value, ok := chatNumber(shaped, "max_tokens"); ok {
		body.Set("max_output_tokens", value)
	}
	for _, field := range []string{"temperature", "top_p", "metadata", "prompt_cache_key", "parallel_tool_calls"} {
		if value, present := shaped.Get(field); present {
			body.Set(field, value)
		}
	}
	if effort := chatField(shaped, "reasoning_effort"); effort != "" && effort != "off" && effort != "none" {
		body.Set("reasoning", transport.NewObj().Set("effort", effort))
	}
	if format := openCodeZenResponsesTextFormat(chatGet(shaped, "response_format")); format != nil {
		body.Set("text", transport.NewObj().Set("format", format))
	}
	tools := make([]any, 0, len(chatList(chatGet(shaped, "tools"))))
	for _, raw := range chatList(chatGet(shaped, "tools")) {
		if tool := openCodeZenResponsesTool(raw); tool != nil {
			tools = append(tools, tool)
		}
	}
	body.Set("tools", tools)
	// Zen's Responses free lane accepts only auto. Unlike Chat Completions it
	// offers no way to disable the two gate tools the lane requires.
	body.Set("tool_choice", "auto")
	return body
}

// openCodeZenResponsesTextFormat is a Chat Completions response_format as a
// Responses text.format object.
func openCodeZenResponsesTextFormat(value any) *transport.Obj {
	format := chatObj(value)
	if format == nil {
		return nil
	}
	switch chatField(format, "type") {
	case "json_object":
		return transport.NewObj().Set("type", "json_object")
	case "json_schema":
		schema := chatObj(chatGet(format, "json_schema"))
		if schema == nil {
			return nil
		}
		out := transport.NewObj().Set("type", "json_schema")
		for _, field := range []string{"name", "description", "schema", "strict"} {
			if value, present := schema.Get(field); present {
				out.Set(field, value)
			}
		}
		return out
	}
	return nil
}

// openCodeZenResponsesTool is one canonical nested function tool as the flat
// Responses function shape.
func openCodeZenResponsesTool(raw any) *transport.Obj {
	fn := chatObj(chatGet(chatObj(raw), "function"))
	if fn == nil {
		return nil
	}
	parameters := chatGet(fn, "parameters")
	if parameters == nil {
		parameters = transport.NewObj().Set("type", "object").Set("properties", transport.NewObj())
	}
	return transport.NewObj().
		Set("type", "function").
		Set("name", chatField(fn, "name")).
		Set("description", chatDescription(fn)).
		Set("parameters", parameters)
}

// openCodeZenResponsesToolChoiceError rejects choices Zen's Responses lane
// would otherwise silently replace with auto.
func openCodeZenResponsesToolChoiceError(canonical *transport.Obj) error {
	choiceValue := chatGet(canonical, "tool_choice")
	if choiceValue == nil {
		return nil
	}
	if choice, ok := choiceValue.(string); ok && choice == "auto" {
		return nil
	}
	return providers.NewError(providers.KindBadRequest, "OpenCode Zen Responses models accept only automatic tool choice.", providers.ErrorOptions{RequestSpecific: true})
}

// openCodeZenResponsesFailure classifies an error event of Zen's Responses
// stream.
func openCodeZenResponsesFailure(event *transport.Obj) error {
	errObject := chatObj(chatGet(chatObj(chatGet(event, "response")), "error"))
	if errObject == nil {
		errObject = chatObj(chatGet(event, "error"))
	}
	if errObject == nil {
		errObject = event
	}
	message := chatField(errObject, "message")
	if message == "" {
		message = "OpenCode Zen reported an error."
	}
	identity := chatField(errObject, "type") + " " + chatField(errObject, "code") + " " + message
	status := 502
	if codexRateWords.MatchString(identity) {
		status = 429
	}
	body := transport.NewObj().Set("error", transport.NewObj().Set("message", message))
	return chatClassifyOrdered(status, body)
}

// streamOpenCodeZenResponses sends one canonical request to Zen's Responses
// endpoint and yields canonical chat chunks.
func (a *openAICompatible) streamOpenCodeZenResponses(ctx context.Context, canonical *transport.Obj, call providers.Call) iter.Seq2[json.RawMessage, error] {
	return func(yield func(json.RawMessage, error) bool) {
		if shapeErr := openCodeZenResponsesToolChoiceError(canonical); shapeErr != nil {
			yield(nil, shapeErr)
			return
		}
		headers := a.headers(chatMerge(map[string]string{"Accept": "text/event-stream"}, a.sessionHeaders(canonical, call.SessionID)))
		response, callErr := a.requestStream(ctx, "/responses", providers.Request{
			Method:  http.MethodPost,
			Headers: httpHeaders(headers),
			JSON:    openCodeZenResponsesBody(canonical, call.ModelID),
		})
		if callErr != nil {
			yield(nil, callErr)
			return
		}
		defer response.Body.Close()
		if call.OnHeaders != nil {
			call.OnHeaders(response.Header)
		}
		for chunk, streamErr := range responsesChunks(response.Body, call.ModelID, openCodeZenResponsesFailure) {
			if !yield(chunk, streamErr) {
				return
			}
		}
	}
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
		if accumulator.finishReason() == "length" {
			return nil, providers.NewError(providers.KindTruncated, "The model used the whole max_tokens budget before answering.", providers.ErrorOptions{Headers: responseHeaders})
		}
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
