# ruby.cpp environment variables

All are optional. Defaults are the tuned settings; the diagnostics print to stderr and cost nothing when unset.

## Diagnostics

| Variable | Tool | What it prints / does |
|---|---|---|
| `RUBY_EXTEND_LOG=1` | engine | per `extend`: phase times (setup, first pass, tables, wide, seed, passes, free, tail). Syncs each phase: diagnosis only |
| `RUBY_SRV_TIMING=1` | ruby-server | per request: tokenize+match, restore, system-prompt span and snapshot, span, snapshot, last token (ms) |
| `RUBY_SNAP_LOG=1` | engine | per synchronous snapshot: size, parts, copy and memcpy time |
| `RUBY_LOAD_LOG=1` (`=2`: synced) | ruby-server, engine | load phases: model, tokenizer, engine (buffers, register, policy, draft, pool) |
| `RUBY_WIDE_LOG=1` | engine | per wide prefill: chunks, arena peak, staging, copied MiB, VRAM free, seed copies |
| `RUBY_BOX_STATS=1` | ruby-engine | GPU spin time waiting for CPU plans / results (`--mode while`) |
| `RUBY_LOGIT_HASH=1` | ruby-engine | hash of the verified logits (bit-exactness check; use with `RUBY_DEC_FAST=0`). Baseline (6000-token code prompt, n 150, eager): `1b5afb3960a2353a` (v0.1-v0.2: `6fb90ab9d0b5cfeb`, before the GDN commit-rounding fix) |
| `RUBY_LOGIT_DUMP=1` | ruby-engine | with `RUBY_LOGIT_HASH`: each position's hash and committed token (find where two runs diverge) |
| `RUBY_XBENCH=n1,n2,...[:reps]` | ruby-engine | after the prefill, times extends of n tokens from a restored snapshot (the server's cached-turn case), then exits |
| `RUBY_XBENCH_PROF=1` | ruby-engine | with `RUBY_XBENCH`: `cudaProfilerStart/Stop` around the last rep (nsys `--capture-range=cudaProfilerApi`) |
| `RUBY_CUPROF=N` | ruby-engine | profiler range over N eager rounds (from round 10) |

## Exactness and speed switches

| Variable | Default | Effect |
|---|---|---|
| `RUBY_TC=0` | on | exact mat-vec kernels everywhere (lockstep against the reference) |
| `RUBY_DEC_FAST=0` | on | exact decode kernels, keeping tensor-core prefill |
| `RUBY_POOL_OLD=1` | off | the CPU expert pool's old barrier (waits for every worker; stalls under CPU load) |
| `RUBY_PRIO=1` / `2` | 0 | coordinator, PLE and pool threads at highest priority / also high priority class |
| `RUBY_QSA=0` | on | dense attention instead of QSA top-k |

## Prefill

| Variable | Default | Effect |
|---|---|---|
| `RUBY_WIDE=<rows>` | 510 | wide (layer-major) prefill chunk cap; `0` = off |
| `RUBY_WIDE_MIN=<tokens>` | 27 | spans below this use the graph of W-token passes instead of wide |
| `RUBY_WIDE_STAGE_MIN=<tokens>` | 384 | spans below this read missing experts from host memory instead of staging all of them |
| `RUBY_WIDE_STAGE=0` | on | never stage missing experts |
| `RUBY_WIDE_FIRST=0` | on | cached extends: an eager first W-token pass before the wide chunks (the old path) |
| `RUBY_WIDE_NB=1` / `2` | auto | force one / two expert staging buffers (auto: one when the second costs chunk rows) |
| `RUBY_WIDE_MARGIN=<MiB>` | 128 | VRAM left free when sizing the wide chunk |
| `RUBY_PF_GRAPH=0` | on | host-driven prefill passes instead of graphs |

## Load

| Variable | Default | Effect |
|---|---|---|
| `RUBY_PREFAULT=<threads>` | 8 | threads touching the expert pages before they are pinned; `0` = off |
