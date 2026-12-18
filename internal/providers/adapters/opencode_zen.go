package adapters

import (
	"context"
	"crypto/sha256"
	"encoding/json"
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

const openCodeZenUserAgent = "opencode/latest/2.6.4/cli"

var openCodeZenSessionShape = regexp.MustCompile(`^ses_[0-9a-f]{12}[0-9A-Za-z]{14}$`)

const openCodeZenSessionMemoLimit = 1024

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
