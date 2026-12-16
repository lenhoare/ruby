# White-box flags

Every white-box feature is off until you pass its flag. With no flags, ruby-engine and ruby-server behave as in v0.1: the logit hash and the lockstep run are unchanged. The spec is `../whitebox-spec.md`.

## ruby-server

| Flag | What it turns on |
|---|---|
| `--snapshots N [--snapshot-gib G]` | Pinned snapshots by ID, held in host RAM. The oldest is evicted once there are more than N, or more than G GiB (default 4). |
| `--deterministic` | Runs every expert with the GPU's kernels: experts that aren't resident are streamed over PCIe instead of run on the CPU. Output then doesn't depend on which experts happen to be resident. **Needed for exact rewinds.** |
| `--signals` | Per-token signals in replies: the standard `logprobs` field and the custom `ruby_signals` field. |
| `--probe-layers 12,20,28 [--probe-tokens 4096]` | The `ruby_probe` field: the chosen layers' inputs for each generated token, fp16. |

### Snapshot endpoints (only with `--snapshots`)

| Endpoint | Body / result |
|---|---|
| `POST /snapshot` | Body `{"at": "turn_end" \| "prompt", "kv": false}`. Returns `{id, at, tokens, bytes, kv_on_host, sampling, ms, evicted}`. `prompt` means the state before the last reply. |
| `POST /snapshot/{id}/load` | Sets the session back to that state. Its sampling settings become the next request's defaults; fields the request sets still apply. |
| `DELETE /snapshot/{id}` | Drops the snapshot. |
| `GET /snapshot` | Lists the pinned snapshots. |

An unknown or evicted ID returns 404; a bad `at` returns 400.

### Request fields

| Field | Needs | Gives |
|---|---|---|
| `"logprobs": true`, `"top_logprobs": n` (n ≤ 20) | `--signals` | `choices[0].logprobs = {content: [...], reasoning_content: [...]}` in OpenAI format. Thinking tokens go in `reasoning_content`. |
| `"ruby_signals": true` | `--signals` | `ruby_signals`: per token `token_ids`, `logprob`, `entropy`, `margin` and `span`. Per span (`thinking` up to and including `</think>`, then `answer`): token count, mean entropy, mean logprob, drafts accepted and drafts rejected. `routing`: per-span expert counts as [layer][expert]. |
| `"ruby_probe": true` | `--probe-layers` | `ruby_probe = {layers, dim, tokens, dtype: "f16", data: {layer: base64}}`. One row per generated token after the first; each row is that layer's attention input. |

Where the fields go:
- Non-streamed replies: at the top level of the reply, except `logprobs`, which goes in `choices[0]`.
- Streamed replies: in the final chunk.
- Anthropic `/v1/messages`: in the message, or in `message_delta` when streaming.

Asking for a field whose flag is off returns 400.

## ruby-engine (offline)

| Flag | What it does |
|---|---|
| `--signals` | Computes the per-token signals during decode. |
| `--signals-check` | Eager mode. Checks each token's logprob, entropy, margin and top-5 against a double-precision host computation from the same logits. Also checks that the draft counts add up. |
| `--deterministic` | Same as on the server. |
| `--dump-layers L,L --dump-out f [--dump-every N]` | Eager mode. Writes every prompt and generated position (or every Nth). Each record is int32 pos, int32 token, then [layers][2048] fp16. A `.json` file next to it describes the format. |
| `--dump-check` | Checks the dumped prompt rows against the reference forward pass, using the same windows with every expert on the GPU. Use it with `--deterministic`; it is exact to fp16 rounding with `RUBY_TC=0`. |
| `--probe-live` | With `--dump-layers`: fills the live probe ring without writing a file, for benchmarks. |

## Results (RTX 3060, IQ3_XXS, `--mode while`, n=512, 2 runs each)

| Context | Off | `--signals` | `--signals` + 3-layer probe | `--deterministic` |
|---|---|---|---|---|
| 2k | 169.7 tok/s | 166.9 (−1.7%) | 168.2 (−0.9%) | 159.1 (−6.2%) |
| 64k | 148.9 | 147.8 (−0.7%) | 147.4 (−1.0%) | 146.0 (−1.9%) |

Exactness and checks:
- With the flags off, the logit hash was `6fb90ab9d0b5cfeb` (v0.1, unchanged by these flags) and the lockstep run has 0 differing positions. After v0.2 the GDN commit-rounding fix re-baselined the hash to `1b5afb3960a2353a` (see ENV.md).
- `--signals-check`: largest errors were 1.3e-6 in logprob, 1.4e-5 in entropy and 0 in margin, with no top-5 mismatches, both greedy and sampled.
- `--dump-check`: 198 prompt positions × 3 layers matched to within 4.7e-4 of each row's largest value.

Snapshots, with `--deterministic`:
- Saving takes 0–6 ms; loading takes 9–15 ms (a copy from host RAM over PCIe).
- A rewind reproduces the original reply exactly, both greedy and sampled with a seed.
- Without `--deterministic`, even repeated identical requests can differ (true in v0.1 as well), because experts run on the CPU round differently from the GPU.

`--deterministic` costs 6% at 2k. It is not part of `--snapshots` because snapshots are useful without exact replay.

Server fix, flags on or off: the request's sampling settings are now applied before the prompt runs. Before, the reply's first token was drawn with the previous request's settings and seed.
