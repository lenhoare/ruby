# White-box harness: using model internals, not just output tokens

**Context:** I own both the inference engine (custom, ~3× llama.cpp on the RTX 3060, KL-matched) and the harness (fitted to Qwen4-35B-A3B, self-built under frontier supervision). So the harness can read more than tokens: logits, activations, routing and recurrent state.

**Goal:** fewer frontier output tokens per solved task. Internal signals decide *when* the frontier model needs to wake up, so it isn't reading transcripts.

**Hard constraint:** don't give back decode speed. Target an overhead under 3–5% of decode tok/s, measured at 2k and 64k contexts.

---

## Model facts that matter (Qwen4-35B-A3B)

- 40 layers in a 3:1 hybrid: 30 Gated DeltaNet (linear attention) + 10 Qwen Sparse Attention (QSA), repeating [GDN, GDN, GDN, QSA] ×10
- QSA: 16 query heads, 2 KV heads. KV cache ≈ 20.6 KiB/token (bf16)
- MoE: 256 routed experts, 8 routed + 1 shared active per token. Hidden size 2048
- **Gated residuals:** each layer RMS-normalises and mixes **4 residual branches**, so there is no single "residual stream"
- **N-gram embeddings:** a 10M-entry table adds bigram/trigram info at layer 2, so early layers are heavy on surface patterns
- 2B MTP head, already used for multi-token decoding
- TODO: check `config.json` for the GDN head sizes (state size below assumes Qwen3.5-style dims)

---

## Ideas, ranked by value for effort

### 1. Token-level uncertainty — *nearly free*
- Expose per-token logprob and entropy (and top-k margin) from the sampler, which already has them
- Uses:
  - flag low-confidence spans in identifiers, paths and API names, the likely hallucinations, *before* running anything
  - entropy spikes or sustained high entropy → an escalation trigger for the frontier model
  - loop detection: falling entropy + n-gram repetition
- **Cost:** ~zero. Values computed anyway; send them as a few scalars per token, or summaries per span

### 2. Linear probes on hidden states — *high value*
- Small linear or logistic probes on one or a few layers' activations, predicting:
  - "this attempt will fail"
  - "looping / stuck"
  - "unsure what the task is"
  - "about to emit a bad tool call"
- **Free labelled data:** the step-1 profiling eval gives pass/fail per run. Save the activations during those runs
- **Where to read:**
  - the mixed input to a layer (after the gated-residual mix) is the cleanest single vector
  - prefer **middle layers**; very early ones mostly carry n-gram/surface info
  - natural checkpoints: after each QSA layer (10 points), but start with 1–3 layers
- **Frontier interface:** the harness reduces probe output to a score and flag. The frontier model is woken by a threshold, never sent raw activations
- **Cost control:**
  - read only the **last token** of each step, not every position in prefill
  - copy out **asynchronously** (a separate stream plus pinned host buffer). No sync point in the decode loop
  - run the probe matmul on the GPU (2048-dim dot products, negligible) or on the CPU from the async copy
  - sample every N tokens, or only at tool-call and turn boundaries, if per-token reads cost too much

### 3. Snapshot / branch / rewind state — *unusual and powerful*
- Snapshot = **30 GDN recurrent states** (fixed size whatever the context length; roughly tens of MB, *to verify*) + **QSA KV length pointer** (the KV only grows at the end, so rewinding = moving the pointer back, no copy)
- **Cost:** a device-to-device copy of tens of MB ≈ well under 1 ms at ~360 GB/s. Restoring the KV is free
- **Likely already built:** multi-token decoding must roll GDN state back when draft tokens are rejected. Expose that mechanism to the harness
- **Uses:**
  - checkpoint before risky steps (edits, tool calls); rewind on test failure without re-running the prompt
  - branch 2–3 attempts from one state and keep the best (cheap tree search, judged by tests or probes)
  - rewind to the start of `<think>` and retry with different sampling (ties into phase-aware sampling)
- **Memory:** keep a small ring of snapshots in VRAM if headroom allows, otherwise in pinned host RAM

### 4. Steering vectors — *the harness-shaped alternative to a LoRA*
- Directions added to the activations at chosen layers: "concise", "commit to a tool call now", "stop deliberating", "follow the format"
- Derive them from contrastive pairs (mean activation difference), using profiling data again
- Tunable and reversible at runtime, per phase (e.g. off inside `<think>`, on for the answer)
- **Cost:** one vector add per steered layer per token. Negligible
- **Risk:** can quietly hurt quality. Every vector must be checked against the KL reference and the held-out eval

### 5. MoE routing telemetry — *cheap side channel*
- Expert IDs and gate weights are already computed. Log routing histograms per span
- Uses: a task-type / difficulty signal, a feature for the probes, drift detection, and engine-side **hot-expert caching** hints
- **Cost:** a few bytes per layer per token. Aggregate on the GPU and copy out per step

---

## Performance budget (non-negotiable)

| Mechanism | Per-token cost | Rule |
|---|---|---|
| Logprob / entropy | ~0 | always on |
| Routing telemetry | ~0 | aggregate on GPU, copy per step |
| Probe read (1–3 layers, last token) | small | async copy only, no sync in decode loop |
| Probes at every QSA layer | moderate | only if the budget allows; otherwise sample |
| Steering | ~0 | per-layer vector add |
| Snapshot | < 1 ms per snapshot | only at checkpoints, not every token |

- Benchmark every feature on/off at **2k and 64k decode** and with **multi-token decoding enabled**
- Recheck **KL vs the exact reference** after any change that touches the forward pass (steering, hooks)
- Make every hook compile-time or runtime switchable, so the fast path stays the fast path

---

## Guardrails (self-building harness)

- **Freeze the eval set:** profiling tasks and expected answers are written by me or the frontier model; Qwen can't edit them
- **Held-out set:** never tune probes, steering or the harness on it
- **Frontier's main job:** spotting Qwen's blind spots, not fixing its code
- **Log frontier input/output tokens from day one** (baseline + the story for later)

## Main metric

**Frontier output tokens per solved task**, with solve rate alongside. Every white-box feature has to lower it without lowering solve rate or decode speed.

---

## Suggested order

1. Logprob/entropy signals + routing telemetry (free, start now)
2. Save activations during the step-1 profiling runs (the data for probes)
3. Expose snapshot/rewind from the existing MTP rollback code
4. Train the first probe ("will this attempt fail?") and wire it to frontier escalation
5. Steering experiments, gated by the KL and held-out eval