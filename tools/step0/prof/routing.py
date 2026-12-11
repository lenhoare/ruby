"""Reads Strata --dump-routing traces (int32 layer, int32 k, k x int32 ids, k x f32 weights per record)."""
import struct, sys, collections
from pathlib import Path

NL, NE, SLOTS = 40, 256, 5596


def load(p):
    b = Path(p).read_bytes(); o = 0; recs = []
    while o < len(b):
        layer, k = struct.unpack_from("<ii", b, o); o += 8
        ids = struct.unpack_from(f"<{k}i", b, o); o += 4 * k + 4 * k
        recs.append((layer, ids))
    return recs


def counts(recs):
    c = collections.Counter()
    for layer, ids in recs:
        for e in ids:
            c[(layer, e)] += 1
    return c


def hit_rate(recs, hot):
    n = h = 0
    for layer, ids in recs:
        for e in ids:
            n += 1; h += (layer, e) in hot
    return h / n


traces = {Path(p).stem.replace("-routing", ""): load(p) for p in sys.argv[1:]}
for name, recs in traces.items():
    ks = collections.Counter(k for _, ids in recs for k in [len(ids)])
    c = counts(recs); tot = sum(c.values())
    print(f"\n== {name}: {len(recs)} records, k sizes {dict(ks)}, {tot} expert uses, {len(c)} distinct of {NL*NE} (layer,expert) pairs")
    for frac in (0.1, 0.25, 0.5):
        top = sum(v for _, v in c.most_common(int(frac * NL * NE)))
        print(f"   top {int(frac*100):2d}% of pairs cover {100*top/tot:5.1f}% of uses")
    per = collections.defaultdict(list)
    for layer, ids in recs:
        per[layer].append(set(ids))
    reuse = []
    for layer, seq in per.items():
        r = [len(a & b) / len(b) for a, b in zip(seq, seq[1:]) if b]
        reuse.append(sum(r) / len(r))
    print(f"   step-to-step reuse (same layer, next dispatch): {100*sum(reuse)/len(reuse):.1f}% of experts were used in the previous one")
    lay = [len({e for l, ids in recs if l == L for e in ids}) for L in range(NL)]
    print(f"   distinct experts touched per layer: min {min(lay)} max {max(lay)} mean {sum(lay)/len(lay):.0f}")

print(f"\n== static hot set of {SLOTS} pairs (the cache Strata sized), chosen from one trace, tested on another (hit rate)")
names = list(traces)
print("   built from \\ tested on: " + "  ".join(f"{n:>7s}" for n in names))
for a in names:
    hot = {p for p, _ in counts(traces[a]).most_common(SLOTS)}
    print(f"   {a:>22s}: " + "  ".join(f"{100*hit_rate(traces[b], hot):6.1f}%" for b in names))
allc = counts([r for t in traces.values() for r in t])
hot = {p for p, _ in allc.most_common(SLOTS)}
print("   built from all three:   " + "  ".join(f"{100*hit_rate(traces[b], hot):6.1f}%" for b in names))
for slots in (2048, 4096, 5596, 7168, 8192):
    hot = {p for p, _ in allc.most_common(slots)}
    hr = [hit_rate(traces[b], hot) for b in names]
    print(f"   all-trace hot set of {slots:5d} slots ({slots*1.12/1024:4.1f} GiB): " + "  ".join(f"{100*h:6.1f}%" for h in hr))
