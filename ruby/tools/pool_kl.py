# pool_kl.py: rule 3 pooled over several streams. Per stream: the study's per-position KL (ruby-study --kl-out) and
# llama.cpp's (ruby-oracle --kl-ref kl.txt "values" line). Pooled mean, p99, top-1 for llama.cpp, ruby and each nudge;
# verdict as ACCEPTANCE.md rule 3: llama.cpp's mean and p99 inside or above ruby's nudge spread.
# Usage: python pool_kl.py dumpdir... (each dumpdir has kl-ruby.txt; dumpdir-kl/kl.txt holds llama.cpp's)
import math, sys

def read_lines(path):
    out = {}
    for line in open(path, encoding='utf-8'):
        parts = line.rstrip('\n').split('\t')
        if len(parts) == 3 and ',' in parts[1] or (len(parts) == 3 and parts[1] and parts[2] and set(parts[2]) <= {'0', '1'}):
            out[parts[0]] = ([float(x) for x in parts[1].split(',')], [c == '1' for c in parts[2]])
    return out

def p99(v):
    s = sorted(v)
    return s[min(len(s) - 1, math.ceil(0.99 * len(s)) - 1)]

pool = {}
for d in sys.argv[1:]:
    runs = read_lines(d + '/kl-ruby.txt')
    runs['llama.cpp'] = read_lines(d + '-kl/kl.txt')['values']
    n = len(runs['ruby'][0])
    for k, (v, t) in runs.items():
        if len(v) != n:
            sys.exit('%s: %s has %d positions, ruby %d' % (d, k, len(v), n))
        pool.setdefault(k, ([], []))
        pool[k][0].extend(v)
        pool[k][1].extend(t)
    print('%-40s %d scored positions' % (d, n))

print('\n%-12s %12s %12s %9s' % ('', 'mean KL', 'p99 KL', 'top-1 ='))
stats = {}
for k in ['llama.cpp', 'ruby'] + sorted(x for x in pool if x.startswith('nudge')):
    v, t = pool[k]
    stats[k] = (sum(v) / len(v), p99(v), sum(t) / len(t))
    print('%-12s %12.4e %12.4e %8.2f%%   (%d positions)' % (k, stats[k][0], stats[k][1], 100 * stats[k][2], len(v)))
nudges = [stats[k] for k in stats if k.startswith('nudge')]
lm, lp = stats['llama.cpp'][0], stats['llama.cpp'][1]
mlo, mhi = min(x[0] for x in nudges), max(x[0] for x in nudges)
plo, phi = min(x[1] for x in nudges), max(x[1] for x in nudges)
def where(x, lo, hi):
    return 'inside' if lo <= x <= hi else ('above (ruby better)' if x > hi else 'BELOW (ruby worse)')
print('\nnudge spread: mean %.4e .. %.4e, p99 %.4e .. %.4e' % (mlo, mhi, plo, phi))
print('llama.cpp mean KL %s, p99 KL %s' % (where(lm, mlo, mhi), where(lp, plo, phi)))
print('Rule 3 (pooled): %s' % ('PASS' if lm >= mlo and lp >= plo else 'FAIL'))
