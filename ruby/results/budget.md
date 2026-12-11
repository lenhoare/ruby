# Strata's decode round, by category, and what ruby.cpp could reach

Measured 2026-12-10 on the RTX 3060 12 GB with the code prompt. Kernel times come from the node-trace profile
`tools/step0/prof/strata-code-hagson.sqlite`, analysed by `tools/step0/prof/budget3.py`, over 189 rounds.

How to read the profile:
- Node tracing makes the host feed graphs node by node, so it inflates the gaps, but it leaves kernel durations
  unchanged.
- The union of busy GPU time is 18.2 ms per round. That matches the unprofiled round of 18.1 ms, so in a real run the
  GPU is essentially never idle.
- Kernel times add up to 20.4 ms per round because streams overlap.

Floors are bytes ÷ 360 GB/s. Bytes per round come from the GGUF tensor table, plus the measured distinct experts
(793 MB in the main layers).

| # | Category | Strata ms/round | of which main stream | Bytes/round | Floor ms | Strata % of floor | ruby target ms | Basis for target |
|---|---|---|---|---|---|---|---|---|
| 1 | Routed experts, gate/up + down (40 layers + 2 MTP steps) | 4.76 | side streams, but on the critical path | ~813 MB | 2.26 | 47% | **2.9** | Prototype at 66% on IQ3_S already (×1.43); 78% with the known fixes |
| 2 | Expert routing + CPU expert pool (fetch, doorbells, spin-waits) | 1.99 | 0.27 | (PCIe) | – | – | **0.3** on the critical path | Mostly hidden on side streams already |
| 3 | Hyper-connection mixing (`hc_*` up/down-inject, `gr_*` kernels) | 3.24 | 2.96 | ~373 MB | 1.04 | 32% | **1.6** | 65%: small 2.2 MB tensors, so ramp/tail limited unless fused |
| 4 | Dense mat-vecs (GDN/attn projections, shared expert, router, MTP layer) | 5.45 | 2.88 | ~1,240 MB | 3.45 | 63% | **4.4** | ~78%; kbench: large K-quant tensors already 60–86% |
| 5 | Verify head (exact full vocab, Q6_K) | 1.44 | 1.44 | 417 MB | 1.16 | 81% | **1.3** | Near floor already |
| 6 | Draft head (106k-row Q6_K, 2 per round) | 1.09 | MTP stream | 358 MB | 1.00 | 92% | **0.7** | Lossy 4-bit copy of the draft rows: verify stays exact, only acceptance can move (must measure) |
| 7 | GDN recurrence + attention compute | 1.73 | 1.46 | ~126 MB state | ~0.4 | – | **1.0** | Fusion |
| 8 | Small glue (norms, quantize, swiglu, copies, sampling) | 0.71 | 0.41 | – | – | – | **0.3** | Fusion into the neighbouring kernels |
| | **Total GPU work** | **20.4** (18.2 busy) | | | **~9.3** | | **~12.5** | |

Notes:
- Category 4 has had about 0.25 ms of head-shaped calls moved to category 5: `b6_mmvq_rows` with grid 124160
  and `q6_k_mmvq` with grid 248320, about 0.2 calls per round between them.
- The draft head can't overlap the verify, because the two depend on each other. It sits on the critical path in
  both engines.

## Where the savings would come from (ruby target vs Strata)

| Category | Saving ms/round | Confidence |
|---|---|---|
| Routed experts | −1.9 | High: prototype measured |
| Hyper-connection mixing | −1.6 | Medium: not prototyped; Strata runs at 32% of floor |
| Dense mat-vecs | −1.1 | Medium-low: Strata already decent on the large tensors |
| GDN + attention | −0.7 | Medium |
| Draft head | −0.4 | Medium: depends on acceptance with a 4-bit draft head |
| Glue | −0.4 | Medium |
| Verify head | −0.1 | High |
| **Total** | **≈ −6 ms → ~12.5 ms round** | If each lands only halfway: ~15 ms |

At ~2.27 tokens per round, 12.5 ms ≈ 180 tok/s and 15 ms ≈ 150 tok/s, against Strata's ~125.

## Hyper-connection prototype result (2026-12-10, all 80 Q8_0 reads, cold L2, 3 tokens)
| version | us/read | ms/round (x80) | vs Strata |
|---|---|---|---|
| Strata fused_gr_read_multi | 36.8 | 2.94 | 1.00 |
| ruby two kernels (rhc.cu) | 32.5 | 2.60 | 1.13 |
| ruby persistent (rhc_fused.cu) | 29.2 | 2.34 | 1.26 |
| ruby persistent, prologue from previous epilogue | 25.9 | 2.07 | 1.42 |
Worst error 5.5e-7 (Strata ~7e-3). In-kernel timestamps: weights all land by ~17 us (~265 GB/s, the practical
ceiling on this card), then ~7 us of dependent tail (sync, lo, up math) with DRAM idle -> overlap with the next
kernel's weight stream (programmatic dependent launch) is the remaining lever. Budget floors here use 360 GB/s;
the practical ceiling is ~270 GB/s, so floors should be read x1.33.
