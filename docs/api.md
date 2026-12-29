# HTTP APIs

One server answers three APIs over the same model. With API keys configured,
send one as `Authorization: Bearer KEY` or `x-api-key: KEY`.

Requests run at the same time: each takes one step (a prompt chunk or one
token) in turn, so a long generation does not hold the others back. At most
`--max-pending` generations (8 by default) are accepted at once; beyond that the server answers 429 (529
`overloaded_error` in the Anthropic API).

Streaming producers wait when the 64 KiB response buffer is full. A client that then does not take the next
piece of its answer, of up to 64 KiB, within `--write-timeout` seconds (30 by default) counts as gone: the connection is closed, the
stream ends without its last event, and the generation is stopped. When the
HTTP transport drops the response body or request handler, the engine
receives a cancellation signal. The engine checks for cancellation before
running a prompt or generation step.

Without API keys, requests that a web page may have caused are refused with
403: those whose `Host` is a name other than `localhost` and not allowed
with `--allowed-host`, and those whose `Origin` is not the server's own and
not allowed with `--allowed-origin` (see
[Serving](cli.md#serving)). A request body may be 32 MiB and hold some
tens of thousands of JSON values (four per token of the context, at least
65536; the JSON inside the `arguments` strings of OpenAI tool calls counts
too); a larger one is refused with 413 or 400. A body, however small, has `--body-timeout`
seconds (60 by default) to arrive; a slower one is answered 408 and the
connection is closed.

A request that is answered before its body was read (no key, no such path,
no free place, or a `GET`, which needs none) is answered once the client has finished sending, or after
`--body-timeout` seconds: closing earlier would reset the connection under
a client that is still sending, which may then never see the answer. A
client that sends `Expect: 100-continue` is answered at once. Every path
that takes `GET` takes `HEAD` too.

When a text prompt fills the context and leaves no space for an answer,
generation returns HTTP 400. Tokenization can stop early in this case.
`/v1/messages/count_tokens` and `/api/v1/tokenize` still process the
complete input. For `/api/v1/detokenize` the sum of the token byte lengths
must fit the configured body limit (32 MiB by default), measured before
UTF-8 replacement and JSON escaping. Send smaller batches at UTF-8
character boundaries for longer sequences.

## Long answers

The server notices that a client has left only when a write to it fails,
and stops generating for a client that has. So a response sends something
every `--heartbeat` seconds (2 by default) while it has nothing else to
send:

- A streamed response (`"stream": true`) carries comment lines between its
  events, `: keep-alive`, which the server-sent events format tells clients
  to ignore. They can come before the first event, while the prompt is
  processed.
- A response that is not streamed and is ready within the first heartbeat
  is sent whole, with its status, as usual. One that takes longer is sent
  with status 200, without a `Content-Length`, as spaces followed by the
  JSON; JSON parsers skip white space before a value. If the generation
  then fails, the status can no longer say so: the response ends without
  its JSON (an incomplete transfer), which clients report as a failed
  request. `--heartbeat 0` turns both off; every answer then comes whole,
  and a generation runs to its end even if its client has left. Over
  HTTP/1.0, where a body of unknown length ends by closing the connection
  and a failed answer could not be told from a whole one, an answer that is
  not streamed always comes whole.

When the server is shutting down, a request that is not streamed and was
still generating gets 503, and a stream ends with an error event instead of
its final event. A stream that a client reads always ends with one of the two: its final event
(the answer is complete) or an error event (it is not). One that ends with neither was cut off, and is not complete.

The server keeps the state of recent prompts and answers for reuse (`--prefix-cache`, 4 by default). Only requests
with the same API key reuse each other's. Clients that share a key, or use a server without
keys, may learn from the response time or `cached_tokens` that a recent request began with
a text they send. `--prefix-cache 0` turns it off.

## Speeds and rates

Every answer of a generation carries `timings` beside its usage, in the same form in all three APIs. In
streams it comes with the event that gives the reason of the end (`done`, the last chunk with a
`finish_reason`, `message_delta`). Clients that do not know the field ignore it.

| Field | |
|---|---|
| `cache_hit_rate` | the part of the prompt that was reused from a recent request, from 0 to 1 |
| `cached_tokens`, `processed_prompt_tokens` | prompt tokens that were reused, and those that were computed |
| `prompt_seconds`, `prompt_tokens_per_second` | the time to compute them and its speed (`null` if all were reused) |
| `generated_tokens` | tokens of the answer |
| `generation_seconds`, `generation_tokens_per_second` | the time after the first token, which comes with the prompt, and the speed of the others |
| `time_to_first_token_seconds` | from the start of the generation, waiting included |
| `waiting_seconds` | time the request waited for the steps of others and for its client to read. It is no part of the other times, so the speeds are the model's also when a server is busy |
| `drafted_tokens`, `accepted_tokens`, `draft_acceptance_rate` | tokens that were guessed ahead and checked, those that were right, and their part (`null` without guesses) |

The end of an answer (`done` and the like, or an answer that is not streamed) comes once its state is kept for the next
message. While other requests run that takes a turn of theirs.

`GET /api/v1/status` gives the sums over all generations since the server started. Of cancelled ones
only what was done counts.

Chat requests that exceed the [template limits](cli.md#chat-template-limits)
return HTTP 400. This can happen within the HTTP body size limit, for
example when a template repeats a long tool description.

## OpenAI-compatible

| Endpoint | Notes |
|---|---|
| `GET /v1/models`, `GET /v1/models/{id}` | the served model |
| `POST /v1/chat/completions` | messages, tools, streaming, `stream_options.include_usage` |
| `POST /v1/completions` | one prompt string per request; `max_tokens` defaults to 16 |

Accepted besides the standard fields: `top_k`, `min_p`,
`repetition_penalty`, `reasoning_effort`, and `chat_template_kwargs`
(`enable_thinking`, `preserve_thinking`, and further template variables).
Assistant messages may carry `reasoning_content`, and responses return the
model's reasoning in `reasoning_content`. An earlier answer sent back with
its reasoning still in its text (`<think>…</think>` before the answer, for
Qwen models) is read as that reasoning and that answer, as the model's
template reads it. Tool calls of Qwen models are recognised in both forms
the family writes: the XML form of Qwen 3.5 and later and the JSON form of
Qwen 2.5 and Qwen 3. An answer that ends in the middle of a tool call
(`max_tokens` reached) carries no call for it: what there was of the call
is returned as text, with `finish_reason` `length`, since half a call run
as a whole one does something else than was meant. For the same reason a call
that gives a parameter twice is text.

Arguments in the XML form are text, which is read by the types the tool's
schema gives them (`type`, `enum`, `const`, `anyOf`, `oneOf`, `allOf`, and
`$ref` inside the schema). What may be a string is one, unless it is written
as a value of another type the schema names. Without a type, JSON is read as
the value it is. A number is never given as another one: what would change
(`1.10` or `1234567e10` where no number is asked for, an integer of more than
64 bits anywhere) is given as a string of what the model wrote.

Not supported, and refused with a 400: `n` other than 1, `logprobs`, image
content, `suffix`, `echo`, `response_format` other than `{"type": "text"}`,
a `logit_bias` that is not empty, and `tool_choice` `"required"` or a named
function (forcing a call is not supported). They are refused rather than
ignored: an answer in free text where JSON was asked for would look like a
success. `tool_choice: "none"` hides the tools from the model. `functions` and `function_call`, the predecessors
of tools, and `best_of` other than 1 are refused, too. `parallel_tool_calls: false` ends an answer after its first
tool call. (`strict` of a function is not enforced.) Without tools in the request nothing is
read as a tool call: what looks like one is text. Tools are refused for models whose calls ErtLM cannot
read (DeepSeek's). `reasoning_effort: "none"` turns reasoning off. A last message of the assistant is a turn that is
over: the answer begins a new one. At most 16
stop texts of up to 256 bytes each are accepted, and `max_tokens` must be at
least 1. `top_p` is between 0 and 1 inclusive. A `developer` message is
given to the model as a system message unless its chat template knows the
role. `GET /v1/models/{id}` takes the id percent-encoded where it has
characters a path segment cannot hold. Chat requests to a model without a
chat template get a 400; `/v1/completions` works with any model.

## Anthropic-compatible

| Endpoint | Notes |
|---|---|
| `POST /v1/messages` | text, `tool_use`/`tool_result`, `thinking`, streaming |
| `POST /v1/messages/count_tokens` | prompt length |
| `GET /v1/models` (with `anthropic-version`) | the served model |

As in Anthropic's API, the model does not think unless `thinking` is
`enabled` or `adaptive`; `budget_tokens` is not enforced. Thinking blocks carry
an empty `signature`. Image and document blocks, `tool_choice` `any` or
`tool`, `output_config.format` and a last message of the assistant (a prefill) are refused with a 400;
`output_config.effort` is not enforced. `disable_parallel_tool_use` ends an answer after its first tool
use. Consecutive messages of the user, or of the assistant, are combined into one turn, with an empty line
between their texts. Messages with the role `system` are taken where the model's template takes them. `message_start` reports the whole prompt as
`input_tokens`; the `usage` of `message_delta` gives the final split into
`input_tokens` and `cache_read_input_tokens`.

## ErtLM REST API

| Endpoint | Body | Answer |
|---|---|---|
| `GET /api/v1/health` | | `{"status": "ok"}`, or 503 with `"failed"` once the device failed, after which only a new start helps (no key needed) |
| `GET /api/v1/model` | | architecture, context lengths, vocabulary size, size, device, default sampling, whether tool calls are read |
| `GET /api/v1/status` | | requests, tokens, cache hit rate and speeds since the start, and how many requests are running or waiting |
| `POST /api/v1/tokenize` | `{"text", "specials": false}` | `{"tokens"}` |
| `POST /api/v1/detokenize` | `{"tokens"}` | `{"text"}` |
| `POST /api/v1/generate` | `{"prompt"` or `"tokens", "specials": true, "max_tokens", "sampler", "stop", "stream"}` | `{"content", "finish_reason", "usage", …}` |
| `POST /api/v1/chat` | `{"messages", "tools", "thinking", "preserve_thinking", "reasoning_effort", "template_variables", "max_tokens", "sampler", "stop", "parallel_tool_calls", "stream"}` | `{"reasoning", "content", "tool_calls", "finish_reason", "stop", "usage", "timings"}` |

`sampler` holds the sampling fields (`temperature`, `top_k`, `top_p`,
`min_p`, `presence_penalty`, `frequency_penalty`, `repetition_penalty`,
`seed`). Messages are `{"role", "content", "reasoning", "tool_calls":
[{"id", "name", "arguments": {…}}], "tool_call_id"}`.

`finish_reason` is `end` (the model ended its turn), `stop` (a stop text was
reached; `stop` names it), `length` or `cancelled`. `usage` counts
`prompt_tokens`, `cached_tokens` (reused from a recent request),
`completion_tokens`, and the seconds spent on each.

A streamed response is server-sent events: `start`, then `progress` before the first pass over the prompt and
after each (`prompt_tokens`, `cached_tokens`, and `processed_tokens`, those that are done, the cached ones
among them), `reasoning`,
`content` (`text`, and `tokens`, the number generated so far) and `tool_call` as they are produced, then
`done` (or `error`).

Errors are `{"error": {"kind", "message"}}` with an HTTP status: 400 for a bad
request, 401 without a valid key (with a `WWW-Authenticate` field, which says `invalid_token` if a bearer token was refused), 403 for
a request a server without keys does not take (see above), 404 for an
unknown path or model, 405 for a wrong method (with an `Allow` field), 501 for a method the server does not know, 408
for a body that did not arrive in time, 413 for a body over the limit, 429
when too many generations are pending, 500 when the model fails, 503 when it
finds no memory for the request (a shortage while an answer is written only delays it, unless memory
stays short) or when
the server is shutting down. The OpenAI and
Anthropic APIs report the same statuses in their own error shapes
(`permission_error` for 403; `server_error` and `api_error` for 500 and
503).
