package adapters

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"net/http"
	"regexp"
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
