# plowrt's OpenAI surface: what it serves, and what it refuses

Audited 2026-09-07 against the OpenAI API and against `zai-org/GLM-5.3`'s own
`chat_template.jinja`. Everything below is either fixed and covered by a test, or listed as a
known gap. `scripts/glm53_api_check.py` is the live battery: one case per defect found, run it
against any serving plowrt.

## 1. The chat prompt now comes from the checkpoint

plowrt had **no template engine**. Every chat prompt was built by a hand-written Rust function
per model family, chosen by probing the tokenizer for a family marker. Two failure modes, both
of which were live:

- A family matching **no** probe was served **Gemma's** markers, which its own tokenizer spells
  out as ordinary text. Fluent answer, wrong prompt, no error.
- A family that **did** match could still be wrong in detail. Checked against the rendered
  template for GLM-5.3, the GLM builder was wrong four ways:

| | the checkpoint's template | what plowrt emitted |
|---|---|---|
| generation prompt | `<\|assistant\|><think>` — thinking OPEN, 5.3's template has no disable branch | `<\|assistant\|><think></think>` — GLM-5.2's trick |
| system prefix | always emits `<\|system\|>Reasoning Effort: Max` | dropped |
| assistant history turn | `<\|assistant\|><think></think>{content}` | `<\|assistant\|>{content}` |
| `role: "tool"` | `<\|observation\|><tool_response>…</tool_response>` | rendered as a **user** turn |

`minijinja` now renders the template that ships with the weights.
`serve::template::ChatTemplate` reads `chat_template.jinja`, falling back to the
`chat_template` key inside `tokenizer_config.json`, from the asset dir or its `checkpoint/`.
A test loads the REAL checkpoint file and asserts the render is byte-identical to what
`transformers` produces. The hand-written builders remain the fallback for checkpoints that
ship no template — Kimi-K3 ships none — and an unrecognised family now logs an error instead of
silently getting Gemma's format.

**HF templates are written for Jinja2 on Python and call real `str` methods.** GLM's calls
`content.strip()` on an assistant turn, which minijinja has no notion of, so a multi-turn
conversation failed to render at all until `strip`/`lstrip`/`rstrip`/`startswith`/`endswith`/
`lower`/`upper`/`split` were added through an unknown-method callback. That gap was invisible
to the type checker and to a single-turn smoke test; only the live battery caught it.

**They call real `dict` methods too, and that one was fatal.** `message.get('tool_calls')` is
how a template reads an optional key, and Gemma-4's and Kimi-K2.5's both do it on their first
pass over `messages` — Gemma-4 at `chat_template.jinja:239`, Kimi-K2.5 at `:19`. minijinja has
no dict methods, so `render` failed for **every** conversation with `map has no method named
get`; and because the template itself COMPILED, `ChatTemplate::load` returned `Some` and the
built-in builders were never reached. The server answered **400 to every chat request** for
those families. `get`/`items`/`keys`/`values` are now handled by the same unknown-method
callback, with `get` returning Python's `None` for a missing key so the `a.get(x) or a.get(y)`
idiom stays falsy.

**And they call `strftime_now`, which is worse when it is *guarded*.** Templates stamp the
current date into the system prompt with `strftime_now(fmt)` — `datetime.now().strftime(fmt)`
on the `transformers` side, so local time, not UTC. Three families need it and each broke
differently without it:

| family | how the template calls it | what plowrt did |
|---|---|---|
| gpt-oss | unguarded, `chat_template.jinja:202` | render died, `undefined is not callable` → **400 on every request** |
| Llama-3.2 | `{% if strftime_now is defined %}` … `{% else %}"26 Jul 2024"` | rendered, telling the model **`Today Date: 26 Jul 2024`** |
| Muse-Glimmer | `{%- elif strftime_now is defined -%}` | rendered, **dropping the `Current date:` line** |

The two guarded ones are the dangerous pair: no error anywhere, and the model is simply told
the wrong day. It is now an env function backed by `chrono::Local`, with an unknown specifier
returned as a render error rather than the panic `to_string()` on a failed chrono `Display`
would raise inside a request handler. Llama-3.1 and Llama-3.3 were unaffected — their templates
hardcode the date string instead of calling out for it.

Rendering is verified against a Jinja env configured the way `transformers` configures it
(`ImmutableSandboxedEnvironment`, `trim_blocks`, `lstrip_blocks`, `loopcontrols`,
`raise_exception`, `tojson`), over six conversation shapes — user-only, system+user,
multi-turn, `developer` role, a tool result, and a null-content assistant turn.
`scripts/chat_template_check.py` is that diff, runnable against any models root
(`cargo build -p plowrt --example tmpl_probe` first); the two real-checkpoint tests in
`serve::template` pin GLM-5.3 and Gemma-4 where the weights are present.

| checkpoint | template | render |
|---|---|---|
| `zai-org/GLM-5.3` (`glm_moe_dsa`) | `chat_template.jinja` | 6/6 byte-identical |
| `zai-org/GLM-5.2` (`glm_moe_dsa`) | `chat_template.jinja` | 6/6 byte-identical |
| `google/gemma-4-12B-it` (`gemma4_unified`) | `chat_template.jinja` | 6/6 byte-identical |
| `google/gemma-4-26B-A4B-it` (`gemma4`) | `chat_template.jinja` | 6/6 byte-identical |
| Kimi-K2.5 (`kimi_k25`) | `chat_template.jinja` | 6/6 byte-identical |
| Kimi-K3 | ships none | built-in `k3_chat_prompt` |
| `openai/gpt-oss-20b` (`gpt_oss`) | `chat_template.jinja` | 5/5 byte-identical¹ |
| Llama-3.1, Llama-3.2, Llama-3.3 (`llama`) | `.jinja` / `tokenizer_config.json` | 6/6 byte-identical each |
| `meta-models/Muse-Glimmer-30B` (`muse_glimmer`) | `chat_template.jinja` | 6/6 byte-identical |

¹ gpt-oss's sixth shape — a `tool` message with no preceding assistant tool call — is refused by
the template's own `raise_exception` on both sides, which the server answers as a 400 carrying
the template's message. That is the designed path, not a divergence.

Template support is not serving support. `gpt_oss` and `llama` compile (`devgen`'s `gptoss.rs`
emitter and the dense-GQA path respectively; `llama` also has an `nn-graph` builder), and both
load a stock `tokenizer.json` through the `tokenizers` crate with no per-family fix-up — only
Qwen2 needs one. Every marker their templates emit resolves to ONE id, which is the property
that makes a rendered prompt real rather than literal text: gpt-oss `<|start|>` 200006,
`<|message|>` 200008, `<|end|>` 200007, `<|channel|>` 200005, `<|return|>` 200002 (the ids
`harmony_chat_prompt` documents); Llama `<|begin_of_text|>` 128000, `<|start_header_id|>`
128006, `<|end_header_id|>` 128007, `<|eot_id|>` 128009. `cargo build -p plowrt --features
hf-tokenizer --example tok_probe` checks that for any checkpoint. `muse_glimmer` is **refused by the compiler** (`nn-graph`'s config parser
rejects it, and `devgen` has no arm), so its template rendering correctly is moot until an
emitter exists. Likewise `kimi_k25` — the two Kimi-K2.5 checkpoints on this host hit the
`other =>` arm and cannot be built, and Gemma-4-26B-A4B is refused as MoE.

**Reasoning is split from the answer.** With thinking left open the raw generation is
`<trace></think><answer>`, and `</think>` is `special: false` in GLM's added tokens, so
`skip_special_tokens` does NOT remove it. `content` now carries the answer alone and the trace
goes to `reasoning` (vLLM's name) and, the same text, to `reasoning_content` (llama.cpp's, SGLang's
and DeepSeek's, and vLLM's before its rename), so a client written for any of them finds it; a
turn with only a trace answers `content: null`, on both the buffered and the streamed path.
History accepts `reasoning` or `reasoning_content`.

**Wire shape against OpenAI, vLLM 0.32 and llama.cpp.** Checked by diffing the three servers' raw
JSON for one request on Qwen3-0.6B and parsing plow's with the `openai` SDK's own types (every
response and chunk validates as `ChatCompletion` / `ChatCompletionChunk`). Every body and chunk
carries `system_fingerprint` (`fp_plowrt_<version>`); `choices[].logprobs` and
`message.refusal` are `null` when unset rather than absent, as OpenAI sends them. llama.cpp's
request names are accepted: `reasoning_budget_tokens` / `thinking_budget_tokens` as
`thinking_token_budget`, `reasoning_budget_message` as the text before the close marker
(`reasoning_end` without it), and `reasoning_format` — `"none"` leaves the trace, tags included,
in `content`; `"auto"` / `"deepseek"` split it; anything else is a 400. Not carried: vLLM's
engine-internal fields (`stop_reason`, `token_ids`, `prompt_token_ids`, `kv_transfer_params`) and
llama.cpp's `timings`; plow's own extensions stay `x_plow_*`.

**The asset bundle must carry the tokenizer-side files.** It used to symlink `tokenizer.json`
alone, so the template was unreachable, the Qwen2 pre-tokenizer fix-up could never fire, and
the eos set came from the `config.json` fallback rather than `generation_config.json`.

## 2. The endpoint fixes

**P0, silent corruption**

- **A streaming error was delivered as assistant text.** `delta.content = "[error: …]"` with
  `finish_reason: "stop"` on a **200**. openai-python, LangChain and `vllm bench serve` all
  score that as a successful request and hand the error to the user as if the model said it —
  and the causes are ordinary (no free slot, arrival-rate shed, KV OOM, context overflow,
  device fault). It is now an error object in its own SSE frame with no `[DONE]`.
- **`created` was absent** from every response, chunk and model card. Now stamped once per
  request and repeated across a stream.
- **`finish_reason: "preempted"`** is not a legal OpenAI value; a typed client rejects the whole
  response. Mapped to `"length"`, with the real cause in `x_plow_finish_reason`. It is NOT
  collapsed to `"stop"` — that would be a truncated answer claiming to be complete.

**P1, client-visible**

- Every error now uses the `{"error": {message, type, code}}` envelope. It used to be a bare
  `{"error": "<string>"}`, which openai-python cannot read.
- **Context-length overflow is 400 `context_length_exceeded`**, not 429. Seven raise sites
  across CUDA, AMD, the serve layer and the CPU path used to answer 429 or 500 — a 429 makes
  every OpenAI client retry a request that can never succeed.
- `stop` strings implemented, matched on streamed TEXT (a stop sequence need not be a token and
  can straddle a token boundary), suppressed under `ignore_eos` so benchmarks are unaffected.
- `seed` implemented, mixed into the sampling draw.
- `/v1/completions` accepts all four OpenAI prompt forms; batches are refused explicitly.
- `messages[].content` may be `null`, so an assistant tool-call turn can be replayed.
- Malformed JSON returns the envelope, not axum's plain-text rejection.
- `response_format` `json_object` and `json_schema` on `/v1/chat/completions`. Where the engine
  samples on the host (it honours `temperature`/`top_p`), the schema is compiled to a grammar
  (llguidance) that masks every step: the model can only emit tokens that keep the output a
  valid prefix, end-of-sequence is allowed only once the value is complete, and whitespace runs
  are capped at 24 characters. Constrained rows never draft under speculative decoding and skip
  the device sampler; the next mask is computed on a worker pool while the GPU step runs. The
  vocabulary is built once in the background at startup. Where no grammar applies (device-only
  sampling, a tokenizer without exact token bytes, or a schema the grammar compiler refuses),
  the generation starts inside the object instead. Either way a reply that ended on its own is
  the first JSON value, checked after generation against the schema (the subset of `strict`
  tools; `pattern` and `format` unchecked): output that fails is `500 {"error": {"type":
  "server_error", "code": "invalid_json_response"}}`, an error frame and no `[DONE]` when
  streamed. A streamed reply is sent as one delta once it validates; a grammar-constrained reply
  streams as generated. A reply cut at `max_tokens` is returned as generated, unchecked, with
  `finish_reason: "length"`, as vLLM does. Beside `tools` the turn answers with the JSON
  reply or with calls (the grammar allows exactly those; unconstrained, the reply is checked only
  when the turn made no call, and no `{` is written for the model; `json_object` still requires
  an object). Refused for harmony's channel framing, with `ignore_eos` or `min_tokens > 0`, and
  beside auto tools on Llama 3, whose calls are plain JSON a reply could be read as.
- **Refused rather than silently dropped**: `n != 1`, `functions`, `function_call`,
  `guided_json`, `guided_regex`, `guided_grammar`, `guided_choice`, `structured_outputs`,
  `echo`, `suffix`, `best_of`, and `tools` wherever §2b cannot honor them.
  (`logprobs` / `top_logprobs` were on this list; they are served on the CUDA engine since
  2026-09-27, see below.) A silently dropped `tools` is a confidently wrong answer that scores
  as success.

## 2b. Tool calling

`tools`, `tool_choice` (`"auto"`, `"none"`, `"required"`, a named function), `parallel_tool_calls`,
`strict` function schemas, assistant `tool_calls` and `role: "tool"` results are served on
`/v1/chat/completions`, streamed and not, for any model whose own chat template renders tools in a
call syntax the server parses (`crates/plowrt/src/serve/tools/`). Nothing is keyed on the model
name. The server never executes a tool; it renders the conversation and parses the reply.

**Is it supported?** Decided per model at load: the template is rendered once with a probe tool
(`ToolSupport::probe`). A template that never prints it ignores `tools` (Mixtral, and DeepSeek's
own V3 / R1 / V3.1 / V3.2 templates, which have no tools block) and the request is refused (400,
`param: tools`) instead of answered without them. A model served without a template (built-in
builders: Kimi-K3, DeepSeek-V4 with its Python-only `encoding_dsv4.py`) refuses `tools` and
assistant `tool_calls` history.

**Call syntax**, read from the template's own markers (`ToolFormat::detect`), with one streaming
parser each:

| format | families (template checked) | model output |
|---|---|---|
| `gemma4` | Gemma 4 E4B / 12B / 26B / 31B | `<\|tool_call>call:NAME{k:<\|"\|>v<\|"\|>,n:1}<tool_call\|>` |
| `hermes` | Qwen3, Qwen2.5, Hermes 3 (`tool_use` template) | `<tool_call>{"name": .., "arguments": {..}}</tool_call>` (after any `<think>` trace) |
| `qwen3_xml` | Qwen3.5, Qwen3-Coder | `<tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>`; values typed by the tool's JSON schema |
| `glm45` | GLM-4.5 / 4.6 / 5 / 5.3 | `<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value></tool_call>` |
| `llama3_json` | Llama 3.1 / 3.2 / 3.3 | an answer that opens with `{"name": .., "parameters": {..}}` (or `<\|python_tag\|>`), `;`-separated |
| `mistral` | Mistral v0.3 (`[TOOL_CALLS] [..]`) and v11+ (`[TOOL_CALLS]NAME[ARGS]{..}`) | ids are 9 alphanumerics, as the template requires |
| `kimi_k2` | Kimi-K2 | `<\|tool_call_begin\|>functions.NAME:IDX<\|tool_call_argument_begin\|>{..}`; the id is kept |
| `harmony` | gpt-oss | `commentary to=functions.NAME` messages; `analysis` → `reasoning` |
| `deepseek_v3` | DeepSeek V3 / R1 with a tools template (vLLM's `tool_chat_template_deepseek{v3,r1}.jinja`) | `<｜tool▁call▁begin｜>function<｜tool▁sep｜>NAME\n```json\n{..}\n```<｜tool▁call▁end｜>` |
| `deepseek_v31` | DeepSeek V3.1 with a tools template (vLLM's `tool_chat_template_deepseekv31.jinja`) | `<｜tool▁call▁begin｜>NAME<｜tool▁sep｜>{..}<｜tool▁call▁end｜>` |

A template that renders tools in any other syntax refuses `tools` (400) rather than returning
unparsed calls as text. Llama 3.2's pythonic form (`[f(a=1)]`) is not parsed: only vLLM's
alternative template asks for it; the checkpoint's own template uses JSON.

**Request mapping** (`tools::request`), matching vLLM's hand-off to `apply_chat_template`:
`tools` is passed through unchanged; `tool_calls[].function.arguments` strings become objects
(a template that concatenates strings, DeepSeek's, is re-rendered with the original strings);
a tool-call turn's `content: null` becomes `""` (gpt-oss's template fails on `None`, GLM-4.5's
prints the word `None`); `tool_call_id`, `name`, `reasoning_content` pass through. Validation:
function tools only, names `^[a-zA-Z0-9_-]{1,64}$`, unique, `strict` a boolean; `tool` messages
need `tool_call_id`; history `tool_calls` need `id`, `function.name` and JSON-object `arguments`.
The renderer matches `transformers`' Jinja environment: `trim_blocks`/`lstrip_blocks`,
insertion-ordered maps, `loop.previtem`/`nextitem`, `none is iterable` false, `tojson` as
Python's `json.dumps` (`", "` / `": "` spacing, `ensure_ascii`, `indent`, `separators`,
`sort_keys`, float `repr`), and `strip`/`split`/`replace` with Python's arguments.

**`tool_choice`.**

- `"auto"` (default) renders the tools and parses whatever the model writes.
- `"none"` renders the conversation without `tools` and does not parse.
- `"required"` and `{"type": "function", "function": {"name": ..}}` (also the Responses-API
  `{"type": "function", "name": ..}`) append the format's call opener to the prompt
  (`ToolFormat::opener`): up to the function name for `required` (`<|tool_call>call:`), through it
  for a named function (`<|tool_call>call:get_weather{`). A trace the prompt left open is closed
  first (`</think>`, `<channel|>`). The generation therefore starts inside a call, in the model's
  own syntax. Where the engine samples on the host the rest is CONSTRAINED (see "Constrained
  calls" below): only a declared function's name (the named one, for a named choice) and
  arguments matching its `parameters` can be sampled, and the turn can end only after a complete
  call. It is still validated: every call must name a declared function and carry a JSON-object
  `arguments`; a turn that ends (`stop`) without such a call fails. A named choice keeps one
  call. vLLM's Gemma 4 parser does not serve `required` / named at all
  (`supports_required_and_named = False`).
- A named function not in `tools`, or a forcing choice with no `tools`, is 400 `invalid_value`;
  other `tool_choice` types (`allowed_tools`, custom) are 400 `unsupported_parameter`.

**`strict: true`** constrains that function's arguments to its `parameters` schema where the
engine samples on the host (below), and validates them when the call ends (`tools::schema`:
`type`, `enum`, `const`, `properties`, `required`, `additionalProperties`, `items`/`prefixItems`,
length / item / numeric bounds, `anyOf`/`oneOf`/`allOf`, local `$ref`; `pattern` and `format`
are not checked). A violation fails the request. Constrained, the arguments stream as written;
unconstrained, a strict call's arguments are held back until they validate and then sent in one
delta (the head with `id` and name goes out at once).

**Constrained calls** (`tools::grammar`). A forced `tool_choice`, any `strict` tool, or tools
beside `response_format` compile the turn to a grammar in the model's own call syntax, masked at
every step like `response_format`: the format's markers pinned to their tokens (the tokenizer's
added tokens), the name one of the declared functions, the arguments the function's schema (for
a forced choice too, as vLLM's `required` does; other tools in an auto turn take any object).
JSON-argument formats embed the schema; Gemma 4's `key:<|"|>v<|"|>` syntax, Qwen3 XML's tagged
parameters and GLM's `<arg_key>`/`<arg_value>` pairs are generated from it (string values run to
their closer, and never contain a marker the format's parser ends a value on). An auto turn with
`strict` tools is free text up to a call opened by its own token (Llama 3's text opener and
harmony's channel framing are left unconstrained). Every format's grammar is tested by sampling
it and parsing the result with the format's own parser. Where no grammar applies (no host
sampler, a tokenizer without exact token bytes, a schema the compiler refuses, `ignore_eos` or
`min_tokens > 0`, which would override the grammar's end), the turn is validated after
generation as before. Constrained `strict` arguments stream as generated only when the grammar
enforces their whole schema: the JSON formats embed it whole (llguidance refuses a keyword it
cannot enforce), while Gemma 4, Qwen3 XML and GLM write `type`, `properties`, `required`,
`items`, `enum`, `const`, `anyOf` and `$ref` themselves; a schema with any other keyword
(`minimum`, `maxLength`, `pattern`, `oneOf`, ...) keeps its arguments held until they validate.

**Validation failures** (forced choice or strict) are HTTP 500 `{"error": {"type":
"server_error", "code": "invalid_tool_call", "message": <the violation>}}` on the buffered path, and
the same error object in its own SSE frame with no `[DONE]` on the streamed path. A turn cut by
`max_tokens` is not validated: it returns what was generated with `finish_reason: "length"`.

**Response.** For these requests the generation is decoded with special tokens KEPT (the call
markers are special tokens in most vocabularies), split for reasoning, parsed, and only then
stripped of the remaining special tokens (a token split across pieces is still removed).
`message.tool_calls` carries `{id, type: "function", function: {name, arguments: <JSON string>}}`,
`content` is the text around the calls or `null`, and `finish_reason` is `"tool_calls"` when the
turn ended on its own (a turn cut by `max_tokens` stays `"length"`).

Streaming sends calls the way OpenAI and vLLM do: the first delta of a call carries `index`, `id`,
`type` and `function.name`; later deltas carry `function.arguments` fragments as the model writes
them, so a client sees the arguments grow token by token. JSON-native formats stream the model's
own argument text; Gemma 4, Qwen3 XML and GLM bodies are transcoded to JSON on the fly (strings
stream as they are written; a schema-typed non-string value goes out when it is complete). The
buffered `arguments` is exactly the concatenation of the streamed fragments. Markers never reach
`delta.content`. With `logprobs: true` each token's entry rides the frame that token produced,
tool-call deltas included.

Once a call's name is read the call stands: arguments cut off by `max_tokens` are returned as
generated (possibly incomplete JSON, `finish_reason: "length"`), as OpenAI returns them; a
transcoded body that breaks its format's syntax is closed into valid JSON at the break. A call
head that does not parse (no name, wrong syntax) is returned as text, markers stripped.

**Reasoning.** The split runs before the call parser, so a trace never reaches `content` or a
call: `<think>` (Qwen3, DeepSeek-R1, GLM; from the packet's `serve.json`), Gemma 4's thought
channel (`<|channel>thought` … `<channel|>`, read from the chat template when the packet declares
no markers; its markers are special tokens, so these requests decode with special tokens kept),
and gpt-oss's `analysis` channel (the harmony parser, with or without tools). This fixes the
Gemma 4 leak where, after a tool result, the model's own `<|channel>thought\n<channel|>` came
back as `thought\n` at the start of `content`. vLLM's `include_reasoning: false` drops
`reasoning` from the response; the trace is still split out and counted in
`reasoning_tokens`.

**Cost.** `tests/tool_stream_bench.rs` (release, `--ignored --nocapture`) measures the per-token
host path: reasoning split, parser, special-token strip and SSE frame build. The parsers scan each
byte once and reuse their buffers; the steady state allocates one buffer per frame (the plain path
allocates two). Measured on the shared H100 host (min of 9 trials, ns per token):

| case | 4978bf03 | tool-perf |
|---|---|---|
| plain text, no tools | 153–173 | 154–169 |
| Gemma 4, no tools (thought-channel split) | — (leaked) | 197–217 |
| tools declared, text answer | 363–398 | 234–261 |
| Gemma 4 call, 16 KB arguments | 600–647 | 309–355 |
| Gemma 4 call, 64 KB arguments | 1603–1794 | 327–366 |
| Hermes call, 16 KB arguments | 671–739 | 306–365 |

The baseline rescanned the buffered call on every token (cost grew with the arguments) and sent
them in one piece at the end; the parsers are now O(1) per token and stream them.

**Parity.** `scripts/llm/toolcall_fixtures.py` renders 7 conversations per family with
`transformers` (`render_jinja_template`, the `apply_chat_template` code path) into
`crates/plowrt/tests/fixtures/toolcall/`; `serve::tools::parity_tests` renders the same
OpenAI-shaped requests through the handler's mapping and must match the text, and the token ids
where the family's `tokenizer.json` is on the host. 23 families: gemma4-e4b, gemma4-12b,
gemma4-31b, qwen3, qwen2.5, qwen3.5, qwen3-coder, llama3.1, llama3.2, llama3.3, mistral-v0.3,
glm4.5, glm5, glm5.3, kimi-k2, gpt-oss, hermes3 (`tool_use` template, tool requests only),
deepseek-v3-tools, deepseek-r1-tools, deepseek-v3.1-tools (vLLM's templates), and the refused
deepseek-v3.1, deepseek-r1 and mixtral. `serve::tools::http_tests` drives
`/v1/chat/completions` end to end over the production router with a scripted dispatcher (tools
streamed and not, parallel calls, every `tool_choice` mode, `strict`, logprobs, reasoning, a tool
loop). `scripts/llm/toolcall_live_check.py` is the live battery (OpenAI Python SDK) against a
serving model.

**No packet re-emit is needed**: the format and the Gemma 4 reasoning markers come from the chat
template the packet already carries in `serve.json`.
- `/health` added alongside `/healthz`; `/tokenize` reports `count`; model cards carry
  `created`; request ids are seeded per process instead of starting at zero; CUDA reads the
  same stop-id sources as the AMD and CPU engines.

## 2c. Images and audio (`PLOW_EMIT_MULTIMODAL=1` packets)

A packet built with `PLOW_EMIT_MULTIMODAL=1` carries one encoder sidecar per tower in the
checkpoint (`mm_vision.pkt`, `mm_audio.pkt`). Each is a `forward.v1` pipeline `mm.encode` with a
rung ladder: `PLOW_EMIT_MM_VISION_LADDER` (images per launch, default `1,2`) and
`PLOW_EMIT_MM_AUDIO_LADDER` (log-mel frames, default `400,1000,2000,3000`). `model.pkt` also gets
a `plow.multimodal.v1` section (placeholder ids, processor parameters, slab size). plowrt reads
only that metadata. It has no per-model code, so adding a model means emitting its towers.

- **Request parts.**
  - `image_url` and `input_image` accept `data:` URLs only. `http(s)` URLs get 400; the server has
    no fetcher.
  - `input_audio` accepts `format` `wav` (hound), `mp3`, `flac` and `ogg` (Vorbis), the last three
    decoded by symphonia (pure Rust). Any rate is resampled, and channels are mixed to mono. The
    label is a hint: the container decides, and an `audio_url` data URL with no known mime type is
    sniffed. Other formats (`opus`, `aac`, `webm`, ...) get 400. Compressed clips stop decoding at
    `PLOW_MM_MAX_AUDIO_SECONDS`, so a small body cannot expand without bound.
  - Text-only requests render the template exactly as before.
- **Unsupported.** A model without a matching tower answers 400
  `unsupported content type for this model: <kind>`.
- **Discovery.** `/v1/models` cards carry `x_plow_modalities` (`["text","image","audio"]`).
- **The contract fails closed.** The packet loads only if every modality names a processor plowrt
  implements for its kind (`aspect_patches` for images; `semicausal_log_mel` or `waveform_frames`
  for audio), with every required parameter and no parameter plowrt does not implement. Resample
  must be PIL bicubic, and the version must be 1. The version is read before the body. Each
  refusal names the fix: upgrade plowrt or rebuild the packet. The encoder sidecar must take the
  input its processor makes (vision, log-mel or frames); this is checked when the encoder first
  loads. Request handling dispatches on the validated processor, never on a string.
- **Preprocessing** runs on the CPU from the contract's parameters. Images get an
  aspect-preserving resize (Pillow bicubic, fixed point), then patches. Audio becomes a
  semicausal log-mel spectrogram. The template's placeholder expands to
  `begin + n × soft-token + end`, with n computed the way the HF processor computes it.
- **Injection.** Each soft token is a prompt id with bit 31 set, holding a 31-bit content hash of
  (kind, media bytes, row). The LM's `Embed` maps those ids to the pad row. `MmRowsBf16` then
  replaces each of those rows with the encoder's projected row, which a per-engine slab holds
  (`in.mm_slab` plus the hash table `in.mm_table`).
  - Rows are reserved at submit, before any encoder work, staged before the launch, and released
    when the job ends. Cancelled and failed requests release them too.
  - A full slab answers 503 with `Retry-After: 1`. A request whose media need more rows than the
    whole slab answers 400, since a retry cannot succeed.
  - `/metrics` reports, per engine: `plowrt_mm_slab_rows`, `_slab_rows_reserved`,
    `_slab_rows_staged`, `plowrt_mm_slab_full_total`, and `plowrt_mm_encode_total` /
    `plowrt_mm_encode_seconds_total{kind}`. Encode time is measured from submit to rows ready,
    queueing included. When idle, both occupancy gauges must read 0.
  - Images and audio of one request are encoded concurrently, on their own encoder threads.
  - Each engine instance (a model, or one DP rank) owns its slab and its encoders. Encoding runs
    after rank selection, on that rank's device. Both are dropped when the engine unloads.
  - Before launch, every bit-31 id in the prompt must be in the serving engine's table. Otherwise
    the request fails; it is never served the pad row.
  - Because the ids hash the media, the prefix cache and session keys see different images as
    different prompts. Token-batch, mixed-step and the VMM prefix cache all keep working.
  - A cached prompt reuses the KV of its media rows, so its encoder rows are not read again.
    Greedy tokens depend on how the prompt was split into prefill chunks (cold, or after a cache
    hit of N blocks), exactly as for text. The same split gives bit-identical logprobs; a
    different split moves them by bf16 rounding (|Δlogprob| ≤ 0.17 measured), which flips a
    near-tie token ([gemma4-e4b-h100.md](runtime/gemma4-e4b-h100.md#images-and-audio-experimental-plow_emit_multimodal1)).
- **Limits.** These answer 400: `PLOW_MM_MAX_IMAGES` (8), `PLOW_MM_MAX_AUDIO` (4),
  `PLOW_MM_MAX_IMAGE_PIXELS` (40M) and `PLOW_MM_MAX_AUDIO_SECONDS` (30).
- **Streaming, logprobs and tools** are unchanged: media only changes prompt ids.
- **Per model (Gemma 4).**

  | model | image | audio |
  |---|---|---|
  | E4B | yes: gemma4_vision tower (causal LM attention) | yes: USM conformer |
  | 12B | yes: encoder-free 48×48 patches → `vision_embedder` → `embed_vision` | yes: encoder-free 640-sample frames → `embed_audio` |
  | 26B-A4B, 31B | yes: gemma4_vision tower (head_dim 72) | none in the checkpoint |

- **Bidirectional media spans.** A checkpoint whose text config sets
  `use_bidirectional_attention: "vision"` gets `attention: "bidirectional_span"` on its image
  modality. Rows of one image then also attend that image's later rows on the sliding layers, as
  HF does (full-attention layers stay causal; audio stays causal).
  - Span soft-token ids also set bit 30 (30-bit hash). `MmSpanExtent` (op 210) turns the prompt
    ids into each row's remaining run length. `FlashPrefillFp8` i[7] bits 16..31 name that tensor
    on the sliding layers; a row attends keys up to `min(q + extent, kvlen - 1)`.
  - FP8-KV prefill only. Rungs ≥128 run the catalog entry `attn_pf_hd256_sliding_fp8kv_span`
    (`GEN_MEDIA_SPAN=1`). Narrower rungs run the PIPE=0 interpreter path. The causal release
    object is unchanged, so packets built without the flag are byte-identical.
  - Chunking: no prefill chunk and no sliding stage (`stage_rows` from the chunk start) may end
    strictly inside a span. The scheduler cuts the chunk back to the span start; a span that
    starts a chunk is taken whole (it fits: 280 rows max vs 1024-row stages). A prefix-cache hit
    may still end inside a span: those KV rows were computed with the whole span, and the ids
    hash the media.
  - Text-only requests on such a packet run the span object with no spans: about 2% slower in
    that kernel than the causal object (`scripts/gen_kernels/attn_pf_hd256_sliding.py bench`).
- `AttentionF32` (the tower attention) takes head widths of 64 or a multiple of 8 up to 128.

## 3. Refusing to serve from the CPU by accident

plowrt warned and continued when a bundle's target GPU had no matching driver, then served it
from the CPU reference interpreter: stand-in logits, a bare `role:\ncontent` prompt flatten,
and newline-byte stop matching. Fluent, fast, wrong, and indistinguishable from a working
server unless someone reads the log — which is how a GLM-5.3 serve here came up on the CPU
backend and answered "The capital of France is Paris." at fictional speed. A bundle carrying a
compiled device blob with no matching driver is now a hard refusal at startup. A bundle with no
blob is a genuine CPU-reference asset and still only warns.

## 4. Sampling, per-model config and reasoning framing

Audited 2026-09-19. Six defects of one shape: a request field parsed away, or probed for in the
wrong place, and answered with a 200 under different behaviour than it asked for.

**`seed` reached only the path with no model.** `GenParams.seed` was plumbed to the slot, and
exactly one call site passed it on — the no-bucket reference fallback. The CUDA device sampler,
the host resample after a logits download, the batched CPU step and `step_token` all called the
seedless `seeded_unit`, so a fixed `seed` changed nothing on any real serve. One `slot_rng01`
helper owns the draw now and every sampling site goes through it.

**The sampler had six knobs; the API parsed two.** `top_k`, `min_p`, `repetition_penalty` and
`logit_bias` were implemented in `text::sample` and dropped by serde as unknown fields.
`presence_penalty` and `frequency_penalty` are OpenAI-standard, were also dropped, and were not
implemented either — they are additive and count-weighted, not the multiplicative
`repetition_penalty`, so they are their own pass over the row's history. All six are parsed and
applied, along with vLLM's `min_tokens` and `stop_token_ids`.
`SamplingParams::needs_host_logits` is now the single predicate deciding device vs host
sampling, so the eligibility checks cannot drift from the knob set again.

**Nothing was range-checked.** `top_p: 0` truncates the candidate set to nothing and a negative
`temperature` falls through the `<= EPSILON` greedy branch into an inverted softmax. Every field
is validated and an out-of-range value is a 400 naming it, as OpenAI answers.

**`chat_template_kwargs` did not exist here.** `{"enable_thinking": false}` is how every
Qwen3/GLM client turns reasoning off, and `scripts/bench_vllm_rocm.sh` sends exactly that to
vLLM — so both sides of that A/B were rendering different prompts, and plowrt's numbers carried
a thinking trace vLLM's did not. The render context is merged now rather than fixed, so any
variable a template reads can be supplied; `reasoning_effort`, `continue_final_message` and a
per-request `chat_template` ride the same `RenderOpts`.

**The checkpoint's sampling defaults were never read.** `generation_config.json` was parsed for
the eos set only, so every model was served at the stock temperature 1.0 / top_p 1.0 whatever
its authors chose (Qwen3 ships 0.6/0.95/20). `serve::config::ServingConfig` resolves it per
model at load, and resolution is now **request > model default > server default**.

**`opens_reasoning` searched the whole rendered prompt for `<think>`** — and the rendered prompt
contains user text. Asking "what does the `<think>` tag do?" routed the entire answer into
`reasoning_content` and returned an **empty `content`**, on any model, reasoning or not.

The framing is now a `ReasoningMode` decided from the rendered prompt's **suffix**, never a
search of it: `add_generation_prompt` puts the generation prompt last, so only a marker at the
very end is the model's own, and user text can no longer reach it. It is decided PER REQUEST
rather than per model, deliberately — it is the rendered prompt that decides, so one rule covers
the checkpoint's own template, the built-in builders for checkpoints that ship none, and a
request that turned thinking off with `chat_template_kwargs` (which renders the pair CLOSED and
so correctly reads as no trace).

The mode also fixes two disagreements between the two response paths: a trace that opened and
never closed is now reported as all-trace on both (the buffered path used to call it the
answer), and the streamed path FLUSHES its held tail on the terminal chunk. While inside a trace
the router withholds the last few bytes in case they begin the close marker; when generation
ended first those bytes were simply dropped, so streamed `reasoning_content` came back up to
`len("</think>")-1` bytes shorter than what the model produced.

### Thinking control

On a model whose trace markers are single tokens (Qwen3's `<think>`) or special-token-led (Gemma 4), a chat request may bound its trace
and its reply. The mux commits every generated id through `serve::think::ThinkCtl`; it needs no
logits, so it works on every backend.

| Field | Meaning |
|---|---|
| `thinking_token_budget` | vLLM's name and meaning: tokens allowed inside each trace block, a hard cap. A block that reaches it gets `reasoning_end` committed in place of the model's next tokens. `0` renders the template's thinking-off prompt (no thinking beats a truncated trace at small budgets); `-1` / absent = no budget. Below `-1` is a 400. A positive budget on a model whose open marker is neither one token nor led by a special token, or whose close marker is not one token, is a 400. |
| `max_reply_tokens` | plow extension: tokens after the trace. Reaching it ends the request with `finish_reason: "length"` and `x_plow_finish_reason: "reply_cap"`. At least 1 and at most `max_tokens`. |
| `reasoning_end` | plow extension: what ends a block over budget, a bridge sentence and then the close marker (`"…Replying now.<channel\|>"`); `""` = the marker alone. Absent (and no model default): Qwen's budget-ending sentence ("Considering the limited time by the user, I have to give the solution based on the thinking directly now.") then the marker — a bare close left the model deliberating in its answer (Qwen3-0.6B, budget 32: 7 of 20 answers, none with the sentence). Must end with the marker (400 otherwise). A forced end the model already began is resumed, not repeated. |

**Three budgets.** `thinking_token_budget` bounds each trace block, `max_reply_tokens` the answer,
`max_tokens` the whole completion. A thinking budget that would leave the reply no room — the open
marker, the budget, the newline grace, the forced end and the reply cap (else one token) exceed
`max_tokens` — is a 400 naming `thinking_token_budget`, not a turn that ends inside its trace.

**Separation.** With markers that are one token each (Qwen3's `<think>`, Gemma 4's
special-token channel) a stray close marker in the answer is dropped and an open marker there opens
another trace block; prose cannot produce those ids. `scripts/bench/thinking_leaks.py` audits it
against the raw generation (`reasoning_format: "none"`): on Qwen3-0.6B, 20 prompts x 5 budget arms,
greedy and sampled (3 seeds, T 0.8), no marker in an answer, no split that differs from the raw
text, no deliberating answer, streamed = buffered. vLLM 0.32 and llama.cpp with their bare forced
close left deliberation (and llama.cpp a stray `</think>`) in answers on the same prompts.

The budget applies only when thinking is on for the rendered prompt and re-arms per block: Gemma 4
can open a second thought channel after its answer began, and that block gets its own budget (and
is split into `reasoning`, not `content`). The final choice carries `x_plow_thinking: {"blocks",
"forced", "grace_tokens"}`. The chained decode paths (CUDA pipelined lookahead and multi-step
quantum, AMD multi-step, speculative verify) shorten their chain so a forced id only ever replaces
the last token of one; a forced id drops that token's `logprobs` entry.

**Per-model defaults** come from `--chat-defaults <file.json>` (`PLOW_CHAT_DEFAULTS`), keyed by
served model name; a request field overrides its default:

```json
{"gemma26b-thinking": {
  "max_tokens": 450,
  "thinking_token_budget": 160,
  "max_reply_tokens": 120,
  "reasoning_end": "\nStop. Replying now, in the caller's language, one question only.<channel|>",
  "thought_prefix": "<|channel>thought\nThe caller just said",
  "newline_grace": 12,
  "chat_template_kwargs": {"enable_thinking": true},
  "reply_stop_blank_line": true,
  "reply_guard": "voice",
  "reply_guard_lines": {"wait": {"hi": "एक सेकंड, कृपया।"}, "goodbye": {"hi": "धन्यवाद, नमस्ते।"}}
}}
```

`thought_prefix` (defaults only) is appended after the generation prompt when thinking is on and
no call is forced; after a tool result, where the template already opened the channel, only its
seed text is. Its tokens are prompt, not budget. `newline_grace` lets a block run up to that many
tokens past its budget to finish its line before the forced end. An unknown key, an unknown model,
a `thought_prefix` that does not start with the open marker or a budget the model cannot honour
fails startup; each model logs one `chat defaults` line, and the marker ids once on first use.

`reply_stop_blank_line` ends the request (`finish_reason: "stop"`) at a blank line after the reply
has begun; a second paragraph of a spoken reply is narration. `"reply_guard": "voice"` moves
planning lines out of `content` into `reasoning` on both response paths (`serve::reply_guard`):
lines opening with `Wait`, `Hmm`, `Alternatively`, `The user/caller/prompt…`, `Let me`,
`I should`, `*`/`(`/`[`, a short label and a colon (`Who is calling: …`), or a status line
(`Tamil detected.`, `None.`). A line is held only until its prefix settles it, so a spoken line is
released before its newline; lines in Devanagari, Bengali or Tamil script pass. A turn left with
nothing to say (and no tool call) answers the `reply_guard_lines` line for the script of the
caller's last message (`hi` by default), `goodbye` when a moved line talks of ending the call,
else `wait`. `x_plow_thinking.guard_moved` reports a move. The rules are heuristics for voice
traffic and are off unless configured.

`"live_reasoning_end": true` lets a client end a running request's trace from outside, for a
caller who barges in: `POST /v1/requests/{id}/reasoning_end` (the request's `X-Request-Id`,
echoed on its response) answers 200 while the request is in flight under thinking control, else
404 `request_not_found`. The forced `reasoning_end` follows within 16 tokens
(`serve::think::LIVE_CHAIN`): such a request's device-chained decode (pipelined lookahead,
multi-step quantum, speculative verify) is capped at that length so the forced ids never land
inside a chain.

`"reply_regenerate": true` (with the guard): a turn left with nothing to say is generated once
more from its own trace (up to its first close, the close appended if it never closed), its reply
capped at `max_reply_tokens`, before the fallback line is used; the extra tokens count in `usage`.

`"spec_forced_end": true` (with `PLOW_SPEC`): while a block's end is forced, a speculative tick
verifies the remaining forced ids as the row's drafts instead of decoding them one per step. The
target's accepted drafts are the forced ids themselves and only the span's last token is replaced,
so every committed id is the one the verify consumed.

Host-logit steering (CUDA engine only; each biased step samples on the host and leaves the device
fast paths, startup refuses the keys elsewhere), each opt-in and an experiment to be kept only on
a measured improvement:

| Key | Effect |
|---|---|
| `reply_first_bias` | `{"<token text>": bias}` on the first two reply tokens, each text a single token (e.g. `{"*": -10, "Wait": -10}`) |
| `ban_reopen` | −100 on the open marker while replying (a re-opened block is already handled; this removes it) |
| `close_ramp` | `{"tokens": K, "bias": B}`: at line ends over a block's last K budget tokens, a bias on the close marker rising to B (needs a budget) |
| `early_exit_rank` | at a line end inside a trace, close the block when the close marker's logit ranks below N |

A rule's bias is set once the host has seen the token that triggers it (a line end, a close), so
inside each rule's window — the ramp's last K budget tokens, the whole trace with
`early_exit_rank` or `reply_first_bias`, the first two reply tokens — the request decodes one
host-fed token per step: a device-chained step would have taken the next token by its own argmax
before the bias existed. Measured on Qwen3-0.6B (RTX 4050, sm_89, 10 voice turns, greedy, budget
64): `reply_first_bias {"Hello": -100}` changed the one reply that opened with it; `close_ramp`
48/100 let 2 of 10 blocks close before the budget (mean trace 77 → 72 tokens), 48/20 none;
`early_exit_rank` 20 never fired on this model (its close marker ranks low until the trace is
done).

**Engine flags: moving from vLLM, SGLang or llama.cpp.** The server takes those engines'
reasoning and generation flags under their own names, so their command line keeps its meaning
here. They set server-wide defaults: a model's `--chat-defaults` entry goes on top, a request's
own field on top of that (and every request field can be defaulted at either level).

| Engine flag | plow |
|---|---|
| vLLM / SGLang `--reasoning-parser NAME` | checked against the model's template (wrong marker family = startup error); the template's markers split the trace |
| vLLM `--reasoning-config '{"reasoning_start_str", "reasoning_end_str"}'` | start must be the model's open marker; end = the default forced end (`reasoning_end`) |
| vLLM `--default-chat-template-kwargs`, llama.cpp `--chat-template-kwargs` | default `chat_template_kwargs` |
| vLLM `--generation-config auto\|vllm\|DIR`, `--override-generation-config` | sampling defaults; `max_new_tokens` = default `max_tokens` |
| vLLM / SGLang `--chat-template` | template override (file or text) |
| vLLM < 0.10 `--enable-reasoning` | accepted, no effect |
| llama.cpp `--reasoning-budget`, `--reasoning-budget-message` | default `thinking_token_budget`, bridge text |
| llama.cpp `--reasoning-format`, `--reasoning on\|off\|auto`, `--reasoning-effort` | default `reasoning_format`, `enable_thinking`, `reasoning_effort` |
| plow `--reasoning-end`, `--max-reply-tokens`, `--thinking-token-budget` | default forced end, reply cap, budget |

Per request, vLLM's `thinking_token_budget` / `include_reasoning` / `chat_template_kwargs`,
llama.cpp's `reasoning_budget_tokens` / `reasoning_budget_message` / `reasoning_format` and
OpenAI's `reasoning_effort` / `max_completion_tokens` are all read. Startup logs one
`chat defaults` line per model with the effective values and where they came from.

GPU soundness gates for all of the above (byte-identical output across the chained decode paths
under forcing, seeded reproducibility, no-budget TPOT): `scripts/bench/thinking_gates.sh`, run
through `scripts/bench/gpuq.py`. The stress comparison (strict and judged leaks, `finish=length`,
longest reply, p50/p90 first answer, forced %, answer-reasoning %, per endpoint and request
variant, e.g. bridge wordings): `scripts/bench/thinking_stress.py`.

## 5. The catalogue, usage and metrics

- **`GET /v1/models` stamped `created` with `now_secs()` per card**, so it changed on every
  scrape and no client could treat it as an identity. It is the process start, stamped once.
- Cards carry **`max_model_len`** (captured at engine install, so a card never takes the engine
  mutex behind a live tick), `root`, `parent` and `permission`, and **`GET /v1/models/:id`**
  exists. That route is GET-only with a 404 fallback: the admin routes live under
  `/v1/models/`, and a bare `get(...)` answered a POST to `/v1/models/load` with 405 on the
  PUBLIC router, announcing a control plane that listener does not serve.
- **Model aliases** (`--served-model-name ALIAS[=SLUG]`, and `aliases` on the admin `load`).
  Resolved once at the top of each handler so every slug-keyed map — metrics, residency, mux —
  keeps one key per model; the response echoes the name the client sent, as vLLM does. Aliases
  appear in the catalogue with `parent`/`root` naming their target, and are dropped when their
  target unloads.
- **`usage.completion_tokens_details.reasoning_tokens`** is reported for models that frame a
  trace, counted from chunks on both paths — a character split cannot be converted back into a
  token count.
- **`vllm:num_preemptions_total`** and the **`vllm:` prefix-cache pair** join the existing
  `vllm:` block. The prefix pair counts attach REQUESTS and its HELP says so: vLLM counts tokens
  queried and tokens hit, this server never counts the tokens it MISSED, and a token ratio here
  would be fabricated.
- **The request body limit is explicit** (64 MiB). axum's default is 2 MiB, applied by the
  `Json` extractor before any handler runs, so a long-context conversation was refused with a
  bare 413 and no error envelope.

## 6. Template loading

All **four** places HF puts a template are read now: `chat_template.jinja`, `chat_template.json`,
the `chat_template` key in `tokenizer_config.json` **as a string or as the list form**
(`[{"name": "default", …}]`), and the **`chat_templates/` directory**. A checkpoint using one of
the last two used to fall silently through to the hand-written builders.

`tojson` **takes keyword arguments**. GLM's tool path calls `tojson(ensure_ascii=False)`, which
minijinja rejected as too many arguments, failing the whole render. It is now Python's
`json.dumps` byte for byte, `ensure_ascii=True` included (§2b).

## 6b. Stop strings, reasoning framing and empty conversations

Found by serving real checkpoints (Qwen3-0.6B, SmolLM2-360M, Gemma-4-E2B on an M4 Pro) rather
than by a test.

**`stop` corrupted its own output, two ways.** The hold, the release and the cut were three
steps in a row over different strings:

- a token that withheld a tail met the release block in the SAME call and got those bytes
  prepended back in front of what remained, so `stop: ["three"]` over `"Count: "` emitted
  **`"tCoun"`**;
- and the cut is an index into THIS token's delta while it was being applied to the combined
  run, so a match that STARTS inside the withheld bytes re-emitted them — `stop: ["France is"]`
  over a generation of `" France is …"` returned **`" France"`** instead of `" "`.

`apply_stop_strings` now owns all three steps over one ordered run of generated-but-unemitted
bytes, and is a free function precisely so the SEQUENCING can be driven token by token in a
test. Both helpers it calls were already unit-tested and were already correct; nothing exercised
the order they were called in.

**A reasoning trace whose opening marker is not in the first token.** The splitter settled on
leading whitespace, so a model emitting `"\n"` then `"<think>"` never opened a trace at all and
the whole thing — marker included — reached `content`. Qwen3 happens to emit `<think>` as one
whole first token; nothing guarantees that tokenization. The splitter now waits while the
generation is still all whitespace.

**An empty conversation was answered.** `messages: []` rendered a bare generation prompt and the
model invented a question and answered it, with a 200. OpenAI's schema requires at least one
message; `/v1/completions` already refused its empty-prompt equivalent. Now a 400.

**Template rendering was verified, not assumed.** `scripts/chat_template_check.py` against
Qwen3-0.6B, SmolLM2-360M and Gemma-4-E2B: 18/18 conversation shapes byte-identical to
`transformers`' own Jinja2, including the `developer` role, a tool result and a null-content
assistant turn.

## 7. Known gaps, not fixed

- **Sampling is applied on CUDA ONLY.** The gfx950 engine and the CPU/Metal engine both sample
  on device and never hand the host a logit row, so every token is the argmax whatever
  `temperature`, `top_p`, `top_k`, the penalties or `seed` asked for. The host resample
  (`gpu_finish_token`) is reached only from `cfg(cuda)` call sites, and neither
  `serve::cpu_serve` nor the Apple engine contains a sampler.

  The AMD half was already documented. The CPU/Metal half was not, and was found by serving a
  real Qwen3-0.6B on an M4 Pro: five different `seed`s, and `temperature` 0, 0.7 and 2.0, all
  returned byte-identical text. Still deliberate — refusing `temperature > 0` would break every
  existing client and benchmark, and the real fix is to wire the host resample path into the
  shared single-sequence tick. It is no longer only a once-per-process log line:
  `ServeEngine::honours_sampling` is captured at install and reported as
  `x_plow_sampling: "device_argmax"` on the model card, so a client can see it before it sends a
  request whose sampling will be discarded.

  The per-model sampling DEFAULTS above are still read and still plumbed; they simply have no
  effect on these two backends yet, and the card says so.
- **Tool calling** is served per §2b. Not served: `tool_choice` `required` / forced function,
  incremental per-token `arguments` streaming, DeepSeek's `<｜tool▁calls▁begin｜>` and DSML
  syntaxes (no DeepSeek checkpoint ships a template that renders `tools`), and Hermes-3's named
  `tool_use` template (the default template is picked).
- **gpt-oss's harmony channels are split only by its tool parser** (§2b; also without `tools`).
  `ReasoningMode` covers `<think>`/`</think>` (GLM, Qwen3, DeepSeek-R1) and a packet- or
  template-declared pair (Gemma 4's `<|channel>thought` / `<channel|>`, §4 "Thinking control").
- **`logprobs` is served on the CUDA engine only** (chat `logprobs`/`top_logprobs`, completions
  `logprobs` 0..=20, plus vLLM's `logprobs_mode` `raw_logprobs`|`raw_logits` per request and
  `return_tokens_as_token_ids`); other backends refuse it with 400. Values are the raw model
  distribution after the checkpoint's final-logit softcap. A request that asks for them samples on
  the host (one logits-row download per token) and leaves the device multi-step quantum.
  `echo`/prompt logprobs are still refused. Contract and parity: `docs/runtime/gemma4-e4b-h100.md`.
- **No `/v1/embeddings`.**
- **No CORS and no TLS** on the router. API keys are optional (`--api-key`, repeatable, or
  `PLOW_API_KEYS=k1,k2`): when set, every route except `/health` and `/healthz` requires
  `Authorization: Bearer <key>` or `x-api-key: <key>` (401 otherwise), on TCP and on the admin
  UDS. Without keys the body-size limit and the UDS's mode 0600 are the only access controls,
  and a non-loopback bind logs a warning. Put a TLS-terminating proxy in front of a public bind.
  A blanket request timeout is deliberately absent for text, because one would cut legitimate
  long generations; transcriptions have one (`--asr-request-timeout-ms`, 120 s, 504).
- **Reasoning traces spend `max_tokens`.** `max_tokens` still counts trace and reply together;
  `thinking_token_budget` and `max_reply_tokens` (§4 "Thinking control") bound each part, on
  models whose markers are special tokens only.
- **No per-model fairness.** Co-tenants on a device group take turns through
  `cosched::DeviceTurn` with no weight or priority.

## 7b. Running it in production

- **Run plowrt under a supervisor** (systemd `Restart=always`, a Kubernetes pod) that restarts it
  when it exits. The release build is `panic = "abort"`: any panic ends the process instead of
  one request, and nothing inside plowrt brings it back.
- **Probe `/health` (or `/healthz`).** It answers 503 once an engine is dead (a fatal device
  fault poisons the context and every later request fails), so the orchestrator can restart the
  instance or route away from it.
- SIGTERM/SIGINT turn `/health` to 503, stop admission and drain live generations (bounded by
  `PLOW_DRAIN_TIMEOUT_MS`, 30 s when unset) before exiting 0.
- Connection limits: `PLOW_HTTP_HEADER_TIMEOUT_MS` (request head and idle keep-alive, 30 s) and
  `PLOW_HTTP_MAX_CONNECTIONS` (4096 per listener). A consumer that stops reading a stream is
  parked for up to 5 s, then cut with "response consumer is too slow".
- **Transcription** (`POST /v1/audio/transcriptions`, WebSocket
  `/v1/audio/transcriptions/stream`) is served for every audio-LM bundle (Qwen3-ASR, CUDA)
  and every `--asr-packet` model (Nemotron RNNT on its own cohort engine); `/v1/models` lists
  those endpoints on its card. WebSocket `mode: continuous` streams unbounded audio as
  endpointed segments, one `final` each. Limits: 4 MiB body, 0.5 to 30 s of 8 to
  48 kHz WAV (resampled to 16 kHz), 256 concurrent uploads and 256 WebSocket sessions. A full
  queue answers 429 with `Retry-After: 1`; shutdown and a closed dispatcher answer 503; a missed
  deadline answers 504. On SIGTERM `/health` turns 503 first, new transcriptions are refused,
  and WebSocket sessions still receiving audio end with close code 1001. Protocol, fields and
  status table: `docs/runtime/asr.md`. `GET /v1/realtime?intent=transcription` serves the same
  models over OpenAI's Realtime transcription-session protocol (base64 pcm16 / G.711 audio,
  server VAD or manual commits, transcription delta/completed events).

## 8. Unrelated, found while doing the above

`cargo check -p plowrt --features cpu` does not compile on `main`, independent of any of this:
`serve/mux.rs` calls `RuntimeConfig::get().multistep()`, which is `#[cfg(any(cuda, hsa))]`, from
an AMD multistep block that is not itself hsa-gated. Not touched here.

### CPU/Metal model lifecycle and compiler identity

Native CPU/Metal slot engines support the existing private `/v1/models/load`,
`/v1/models/unload`, and `/v1/models/status` API, including explicit asset
registration, aliases, deregistration and preemption of active streams. Status
advertises `capabilities` so a controller can distinguish this support from a
backend without a lifecycle manager. Automatic eviction is not supported on
CPU/Metal. An unloaded model remains registered until `deregister: true`, and
inference returns `model_unloaded` until an explicit load. Controls finish after
client disconnect; public TCP inference does not expose these admin routes.
Native allocation reclamation counters are `null` when they cannot be measured.

`/v1/models` cards advertise `x_plow_endpoints`; text slot models currently list
`chat/completions` and `completions`. Use private status to distinguish registered,
resident and serving models. Resolve a card's `root` before issuing canonical
model controls; aliases share residency and the same control lock.

The compiler writes the network slug and optional serving identity to
`weights.json`. Both packet and device-blob compilation honor `--served-name`.
For a Hugging Face cache snapshot, the network slug comes from the model name,
not the snapshot revision; the default serving identity preserves the HF repo
ID (including organization and case). An ordinary local directory defaults to
its lowercase basename. Output directories do not determine API identity.
`plowrt` precedence is an explicit runtime slug, then manifest `served_name`,
then manifest `network`; alternate client names should use aliases.

Standalone ASR accepts `--served-model-name nemotron-asr-0.6b` and publishes that
exact identity through `/v1/models` and `/v1/models/{id}`, with audio endpoint
capabilities. This separates a public model name from the packet pipeline's
operation name (often `transcribe`). Without the flag, the pipeline name remains
the compatibility default. Standalone ASR does not advertise text inference or
model lifecycle controls.
