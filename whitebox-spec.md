# White-box engine primitives: spec

Status: rev 5, 2026-12-16: **implemented**. See "As built" below for where it differs from the plan, and `ruby/WHITEBOX.md` for the flags, the API and the measurements. Scope: **the engine only**: ruby.cpp, `ruby-engine` and `ruby-server`. No harness work.

## Goal

Expose internal signals and state control from ruby.cpp through `ruby-server`'s OpenAI-style HTTP API, so that a harness can use them later. **Zero cost when switched off.**

## As built (rev 5)

All three phases are in and pass their exit criteria. Where the build differs from the plan below:

- **Exact rewinds need `--deterministic`** (the open question in Phase 1, now settled). Outputs do depend on the expert cache: CPU-computed experts round differently from GPU ones. In v0.1 even two identical greedy requests can differ, also with `RUBY_DEC_FAST=0`.
  - `--deterministic` streams experts that aren't resident over PCIe and runs them with the GPU's kernels, never on the CPU.
  - It costs 6.2% decode at 2k and 1.9% at 64k. It is a separate flag, not part of `--snapshots`.
  - With it, rewinds equal the cold run exactly, greedy and seeded sampling, for both snapshot kinds.
- **Snapshot load is 9–15 ms, not < 1 ms.** Snapshots live in pinned host RAM, and loading copies about 80 MiB back over PCIe. The optional VRAM ring wasn't built. Save is 0–6 ms, because the deferred device copy has mostly finished by the time it's asked for.
- **Sampling settings in snapshots:** stored with each snapshot and applied on load as the next request's defaults. Fields the request sets still win.
- **Server fix, applies with flags off too:** the request's sampling settings are now applied before the prompt runs. Before, the reply's first token used the previous request's settings and seed.
- **Signals add kernels per decode round** instead of being folded into existing kernels:
  - a two-stage logsumexp/entropy/top-20 pass over the window's logits, plus a small kernel that writes the ring records and the routing histogram;
  - the probe adds one copy kernel.

  They are inside the decode graph, with no syncs.

  | Context | `--signals` cost | `--signals` + 3-layer probe cost |
  |---|---|---|
  | 2k | 1.7% | 0.9% |
  | 64k | 0.7% | 1.0% |

  All within the 3% budget.
- **Routing histogram:** summed per span over the whole reply (counts over accepted rows), not copied out per step.
- **Live probe readout:** one fp16 row per chosen layer for every generated token after the first, in a mapped ring, returned in the `ruby_probe` field.
- **Offline dumps:** cover the prompt too, so wide prefill is turned off while dumping. `--dump-check` compares them with the reference forward pass's window passes, with every expert on the GPU. Result: 198 positions × 3 layers within 4.7e-4 (fp16 rounding).

## Principles

- **Off unless asked for.** Every white-box feature is switched on by a command-line flag on `ruby-server` / `ruby-engine`, and is off by default. With no white-box flags, the binary behaves exactly as v0.1:
  - same outputs;
  - same speed;
  - same memory use, so no snapshot memory or extra buffers are reserved;
  - same logit hash (`6fb90ab9d0b5cfeb`) and `RUBY_TC=0` bit-exactness.

  Env vars stay for engine diagnostics only. White-box features don't use them.
- **No extra syncs or launches in decode.** Per-token data goes out through the existing mapped token ring, written by kernels that already run (no new small kernels in the decode graph).
- **Raw data, no policy.** The engine reports signals and carries out state operations. Deciding what they mean (escalation, loop detection, branch choice) is left to whatever uses them.

## Relevant engine facts (verified against v0.1)

- **Shape:** 40 layers, 30 Gated DeltaNet + 10 QSA, in the pattern [GDN ×3, QSA] ×10. Vocabulary 248,320. Hidden size 2048.
- **All 40 layers are MoE:** every layer binds `ffn_*_exps` (256 experts, 8 used) plus a shared expert.
- **Residual branches (hyper-connections):** 4 branches of 2048, so the full residual state is 8192 floats per token (`hc_dim`).
- **GDN:** 16 key heads and 32 value heads, head size 128 (key dim 2048, value dim 4096, conv dim 8192, conv width 4).
- **QSA KV:** 2 KV heads × 256 per QSA layer, bf16, so 20 KiB per token over the 10 QSA layers, plus the QSA index keys.
- **Snapshot size, computed from the buffer sizes in the source:** about 78 MiB without KV, whatever the context length. Per GDN layer:

  | Buffer | Size |
  |---|---|
  | Recurrent state | 2 MiB |
  | Conv state | 96 KiB |
  | MTP draft logs (k, d, g, conv) for the 8-row window | ~0.5 MiB |
  | **Total per GDN layer** | ~2.6 MiB |

  Over 30 layers that's ~77.8 MiB. On top come the PLE history and log, and `h_prev` (32 KiB).
  - A device-to-device copy is estimated at ~0.5 ms.
  - Computed, not measured.
- **`Engine::save/load(Snapshot)` exists.** It captures:
  - all fixed GDN, conv and PLE state, including the MTP draft logs;
  - `h_prev`;
  - the pending deferred commit;
  - the KV and QSA key rows (only when `kv=true`);
  - the position;
  - the token history (`Snapshot.history`).

  How it works:
  - `kv=false` gives an undo that skips the KV rows. New tokens only write rows ≥ the saved position, so rewinding the KV cache just means moving back to the saved position.
  - A deferred save copies on the device first, then to host memory in the background. This path is used only for `kv=false` snapshots up to 128 MiB.
  - The server's prompt cache already uses it.
- **Sampler randomness is counter-based.** Each sampled token's random number is `mix64(seed, position)`, and there is no stored RNG state. Restoring the position and reusing the same seed reproduces the same tokens.
- **Sampling and MTP verification run on the device**, inside a WHILE graph. Accepted tokens go out through a mapped host ring.
  - The MTP verify pass computes full target logits for every position in the window.
- **Routing:** `router_topk*` writes the top-8 expert IDs as int32 and the gate weights as fp32 on the device, in every layer (64 B per layer per token).
- **The server already separates thinking from answer text.** It returns `reasoning_content` (OpenAI) and thinking blocks (Anthropic `/v1/messages`), and closes `</think>` when a reply stops inside its reasoning.
- **The server already returns** `usage` and a `timings` object (with `predicted_ms`). It returns no logprobs today.
- **Launch cost:** short extends are limited by launch count (~13 µs per launch), so adding launches has a real cost.
- **One `Engine` holds one sequence.** Branches run one after another; batched multi-sequence decode doesn't exist in v0.1.

## Phases

### Phase 1: snapshot, branch and rewind

**Flag:** a snapshot store with a count and memory cap. Off means no store and no endpoints.

**Endpoints** (on `ruby-server`):
- `POST /snapshot` (save): returns an ID.
- `POST /snapshot/{id}/load`: restores that state; the next request continues from it.
- `DELETE /snapshot/{id}`: drops it.

**Memory:**
- The server owns snapshot memory: pinned host by default, with an optional small VRAM ring that costs ~78 MiB of expert slots per slot.
- When the count or memory cap is reached, the oldest snapshot is evicted.
- Loading an evicted or unknown ID returns an error.

**Two kinds of snapshot:**
- Turn-level, with the full KV, for restoring into another session.
- Undo, without the KV, for rewinding within the same session.

**Contents and gaps against `Engine::save/load` today:**

| Required | In `Engine::save` today? |
|---|---|
| Recurrent state (GDN) | yes |
| Conv state | yes |
| MTP draft state (draft logs, pending commit, `h_prev`) | yes |
| PLE state | yes |
| KV / QSA key rows (turn-level only) | yes, with `kv=true` |
| Token history | yes (`Snapshot.history`) |
| Sampler RNG state | **gap** |

About the RNG gap:
- There is no RNG state as such; randomness is a function of (seed, position).
- "RNG state" therefore means the sampling settings: seed, temperature, top-k/p, min-p. They are set separately with `set_sampling` and are **not** in `Snapshot`.
- The server's snapshot record must store them and re-apply them on load. A request that explicitly sets sampling overrides them.

**Unverified, test first:** whether outputs are independent of the expert-cache state, i.e. which experts were resident or computed on the CPU at the time.
- The cache state is not in the snapshot, and after a load it differs from the cold run's.
- If CPU-computed and GPU-computed experts round differently, a rewind could diverge from a cold run even with everything above saved.
- If it does, the fix is a deterministic expert path while lockstep is checked, not saving the cache.

**Exit (engine-checkable):**
- Lockstep: save → generate → load → generate gives the same tokens as a cold run from the same state. Check this for both snapshot kinds, and from a branch point with the same and with a different seed.
- Save and load each take < 1 ms of GPU time (estimate ~0.5 ms for ~78 MiB).
- The cap and eviction behave as specified; an unknown ID returns an error.
- With the flag off: logit hash `6fb90ab9d0b5cfeb`, `RUBY_TC=0` lockstep, and decode speed all unchanged.

### Phase 2: free signals

**Flag:** signals on (top-k for logprobs set per request, as in OpenAI's API).

**Per accepted token**, written by kernels that already run, into the token ring:
- Logprob of the sampled token.
- Top-k margin.
- Entropy: one logsumexp pass over the 248k vocabulary, folded into the existing sampling/verify kernel. Accepted tokens only; rejected drafts get no entropy.
- Top-k logprobs (IDs and values), when requested.

**Per MTP window:** the accepted count and the rejected draft count.

**Per step:** a routing histogram over expert IDs (256 × 40 counts), built on the GPU and copied out once per step.

**Thinking and answer kept separate:** every per-token signal is tagged by span (thinking or answer). Window counts and routing histograms are summed separately per span. The server already knows the span boundary at `</think>`.

**API:**
- **OpenAI `/v1/chat/completions`:** the standard `logprobs` field (token, logprob, top_logprobs), for both streaming and non-streaming replies. Plus one custom field holding:
  - entropy and margin per token;
  - per-span totals (tokens, mean entropy, accepted and rejected drafts);
  - the routing histograms per span.
- **Anthropic `/v1/messages`:** no standard logprobs field there, so the custom field only.

**Exit (engine-checkable):**
- Correctness: logprob and entropy match a host-side reference computed from dumped logits, to within float tolerance. Accepted + rejected counts match the draft counts.
- Span split: thinking and answer totals add up to the whole reply, and the split falls at `</think>`.
- API: the fields are present and well-formed, streaming and not.
- Cost: with the flag on, decode at 2k and 64k with MTP on is < 3% slower than with it off.
- With the flag off: logit hash, `RUBY_TC=0` lockstep and speed unchanged.

### Phase 3: probe readout (optional)

**Offline dumps** (`ruby-engine`, flag):
- What: the mixed input to chosen layers, after the gated-residual mix (2048 floats per row).
- Format: fp16.
- Layers: chosen middle layers, set on the command line.
- Frequency: optionally every Nth token.
- Destination: files under `D:\models\qw4-oracle\`, alongside the token IDs and positions, so the rows can be lined up with the text.

**Live readout** (`ruby-server`, flag):
- Rows from chosen layers, copied into the mapped ring: the accepted rows of each MTP window, plus the accepted count.
- Returned through the custom response field or a separate stream.
- No sync in decode.

**Exit (engine-checkable):**
- A dumped row matches the same layer's row from an eager reference run, to within fp16 tolerance.
- The live readout returns rows for accepted tokens only.
- With the flag off, nothing changes. With live readout on, decode cost is < 3% at 2k and 64k with MTP on.

## Data volume per token

Checked against the v0.1 dims: 40 MoE layers, 8 of 256 experts, hidden size 2048.

| Data | Size | Notes |
|---|---|---|
| Phase 2 scalars (logprob, entropy, margin, fp32) | ~12 B/token | ~52 B with top-5 logprobs (5 × int32 ID + fp32 logprob) |
| Accepted / rejected counts | a few bytes per window | |
| Raw routing, compact | ~1 KB/token | 40 × (8 × 1-byte ID + 8 × fp16 gate) = 960 B. The device's own format (int32 + fp32) is 2.5 KiB, so packing is needed to reach 1 KB |
| Routing histogram instead | 256 × 40 = 10,240 counts per step | 20 KiB as uint16, once per step, not per token |
| Probe vector | 8 KB per token per layer (2048 × fp32) | the full 4-branch residual state would be 32 KB. Offline dumps: fp16, middle layers only, optionally every Nth token |
| Snapshot | ~78 MiB per snapshot (not per token) | sampling settings and token history are negligible (history 4 B/token) |

Live traffic is negligible compared with PCIe and token-ring bandwidth. Even 1 KB/token at 180 tok/s is ~180 KB/s.

The only real storage cost is offline probe dumps to `D:\models\qw4-oracle\`: ~240 MB per 10k-token run for 3 layers in fp32, ~120 MB in fp16.

## Performance budget

| Mechanism | When | Rule |
|---|---|---|
| Logprob, entropy, margin, draft counts | only with its flag | inside existing kernels, through the token ring |
| Routing histogram | only with its flag | aggregated on the GPU, copied once per step |
| Snapshot save/load | only with its flag, on request | < 1 ms GPU each, background copy to host |
| Probe readout | only with its flag | chosen layers, accepted rows only, no sync |

Every feature is benchmarked on and off at 2k and 64k decode with MTP on. Anything that touches the forward pass is checked against the logit hash and lockstep with its flag off, where it must equal v0.1.

## Future ideas (not planned)

- **Steering vectors:** directions added to activations at chosen layers, e.g. "concise" or "commit to a tool call".
  - Parked because prompt changes usually get most of the effect, and steering can quietly hurt quality.
  - If ever tried: behind a flag, fused into the residual-mix kernel, and each vector checked against the KL reference.
- **Batched branches:** decoding N branches together so they share expert loads. Needs multi-sequence support in the engine (per-sequence KV and GDN state, routing merged across sequences).

## Later: harness side (out of scope)

For whoever builds the harness; nothing here is engine work.

- Metrics: frontier output and input tokens per solved task, solve rate, frontier wake-ups (with reason and a changed-action flag), and wall time.
- A frozen eval set plus a held-out set. Paired runs with the same tasks and seeds, feature on and off. Roughly 100 tasks resolve a ~10-point change in solve rate; 500–1000 are needed for ~3 points.
- Workspace pairing: each engine snapshot is paired with a git stash or worktree, and each branch gets its own worktree. Rewinding the engine doesn't rewind files.
- The harness keeps its own per-step state (loop-detector window, counters) next to each snapshot ID.
- Uses of the signals: escalation triggers, loop detection, flagging uncertain identifiers, choosing branches by test results, and training probes on labelled runs.
