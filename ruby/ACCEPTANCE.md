# ruby.cpp acceptance rules

Agreed 2026-12-10. They replace the earlier rule "greedy output identical to llama.cpp until the first divergence,
and there the top-2 logits within ~1e-2". That rule cannot be met by any engine that is not bit-identical to
llama.cpp, for the reason below.

## Why the rules look like this

llama.cpp rounds every activation to 8 bits (Q8_1 on its GPU, Q8_K for its CPU experts) before each quantized
mat-vec. That makes the chained model a step function of its input: a 1e-6 nudge of the embedding re-rolls the
rounding of thousands of activations, and the output decorrelates to a noise floor of ~6-9e-2 relative logit error,
~20-25% of router top-8 sets changed, and ~2.5% of argmax tokens flipped. With float activations the model is
well-conditioned: the same nudge moves the logits by 8e-6 and changes no expert. So
- correctness bugs are caught per block, with llama.cpp's own inputs (rule 1);
- chained agreement can only be judged against that noise floor (rule 2);
- quality is judged against a float-activation reference, where noise does not hide a small loss (rule 3).

Even llama.cpp is not stable against itself under this noise: it is deterministic run to run, but dumping tensors
(the eval callback splits its graph and changes kernel fusion) moves its logits like a nudge. Oracle runs used for
rule 3 therefore dump nothing (`--pos none`).

All oracle runs use the token stream Strata was benchmarked on (`results/code-strata.ids`: the code prompt plus
Strata's 512 output tokens), so the oracle and the expert-placement replay describe the same run.

## Rule 1: per block, teacher-forced (`ruby-check`)

Every block gets llama.cpp's own inputs from an oracle dump (`ruby-oracle`, n_batch = n_ubatch = 1, flash attention
off) and is compared on every intermediate. Mat-vecs use the activation image llama.cpp used (Q8_1 for its GPU
mat-vecs, Q8_K for its CPU experts, floats for F32/BF16 weights). The MoE runs llama.cpp's expert choice; the router
is checked separately.
- every block on llama.cpp's inputs: relative error <= 1e-6;
- router: top-k set and order identical;
- mat-vecs fed by ruby's own intermediates may show Q8 rounding flips (up to ~1e-3): allowed when the same mat-vec on
  llama.cpp's input is <= 1e-6 (the "(their input)" rows).

## Rule 2: chained, against the noise floor (`ruby-study`)

ruby's chained forward pass on the forced stream, compared with llama.cpp, must sit inside (or below) the spread of
ruby against 5 nudged copies of itself (every embedding element x (1 + 1e-6 u), u uniform in [-1, 1], seeds 1-5), on
- argmax differences (all positions),
- mean relative logit error (dumped positions),
- router top-8 set differences (dumped positions x layers).

## Rule 3: quality, KL against the float reference (`ruby-study` + `ruby-oracle --kl-ref`)

Reference: ruby with float activations and an fp32 KV cache (same quantized weights). Measure KL(reference || test),
reference first as llama.cpp's `--kl-divergence`: mean, 99th percentile, top-1 agreement with the reference.
- scored on the generated positions only (39 onward on the code stream), as llama.cpp scores only the second half
  of each window: prompt positions are too flat to summarize;
- computed in-process, never from dumped full logits. The one file is the reference summary (`src/kl_ref.hpp`:
  per position the top tokens until <= 1e-4 of the mass is left, at least 1000, plus the lumped tail; ~5.5 MiB for
  the code stream). The estimate is within ~1e-5 of exact full-vocabulary KL;
- **pass**: llama.cpp's mean KL and p99 KL both sit inside or above the spread of ruby's 5 nudged runs (ruby no
  worse than llama.cpp, judged against ruby's own noise rather than one reading against another).
- later, for free: the MTP drafter's acceptance rate is the real-world version of this rule.
- milestone 5 (fast kernels): pool the code, doc and story streams (~1,500 scored positions) to tighten the spread.

## Status

| rule | stream | result |
|---|---|---|
| 1 | check16-nofa (16 positions x 40 layers) | pass: blocks ~1e-7, router 640/640, logits 1.4e-7 |
| 1 | check16-nofa, `--cpu-experts 6` | pass, bit-exact: the CPU expert path (gate, up, SwiGLU, down) equals llama.cpp's CPU backend in every element (640 x 8 experts) |
| 2 | code-strata (552), CPU path on | pass: argmax 13 (spread 12-18), logits 8.1e-2 (7.6-8.5e-2), router 25.3% (22.0-27.2%) |
| 3 | code-strata (513 scored), CPU path on | pass: llama.cpp mean 6.55e-3 inside 6.3-7.2e-3, p99 0.091 inside 0.075-0.135 |
| 1 | check16-nofa, speed pass 4 (reordered float sums, parallel attention) | pass: blocks ~1e-7 to 1e-6, attn.probs 2.6e-6 mean, router 640/640, logits 0 |
| 2 | code-strata, speed pass 4, 10 nudges | pass: argmax 17 (13-20), logits 9.6e-2 (8.9e-2-1.02e-1), router 26.0% (22.5-27.7%) |
| 3 | code-strata, speed pass 4, ref-float-p4 | pass: llama.cpp mean 6.55e-3 inside 6.1-7.4e-3, p99 0.091 inside 0.075-0.129 |
| 1 | check16-nofa, speed pass 5 (float expert partials, kv-head attention, norms) | pass: router 640/640, logits 0; moe.down 5.6e-6 mean |
| 2 | code-strata, speed pass 5, 10 nudges | pass: argmax 17 (11-21), logits 7.7e-2 (7.0e-2-9.5e-2), router 22.7% (21.1-26.7%) |
| 3 | code-strata, speed pass 5, ref-float-p5 | pass: llama.cpp mean 6.55e-3 inside 5.96e-3-8.13e-3, p99 0.091 inside 0.074-0.125 (ruby 5.46e-3 / 0.074) |

## Commands

```
M=D:/models/qw4/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
REF=D:/models/qw4-oracle/code-strata/ref-float.bin
ruby-oracle -m $M --tokens-file results/code-strata.ids -n 0 --pos 0-7,15,31,39-47,63,127,255,511,550 --out D:/models/qw4-oracle/code-strata
ruby-check  $M D:/models/qw4-oracle/check16-nofa --csv results/check16-nofa.csv                  # rule 1
ruby-study  $M D:/models/qw4-oracle/code-strata --ref $REF --make-ref --score-from 39
ruby-oracle -m $M --tokens-file results/code-strata.ids -n 0 --pos none --kl-ref $REF --out D:/models/qw4-oracle/code-strata-kl
ruby-study  $M D:/models/qw4-oracle/code-strata --ref $REF --score-from 39 --llama-kl D:/models/qw4-oracle/code-strata-kl/kl.txt   # rules 2, 3
```

Still open: the QSA top-2048 selection test (indexer scores, top-k, mask) against llama.cpp needs a stream past
~2,050 tokens; the reference forward pass is dense and warns past position 2048.
