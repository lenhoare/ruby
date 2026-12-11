"""Summarizes kbench.csv: cold GB/s per tensor and column count, llama.cpp vs Strata's best variant."""
import csv, sys, collections

rows = list(csv.DictReader(open(sys.argv[1] if len(sys.argv) > 1 else "results/kbench.csv")))
mode = sys.argv[2] if len(sys.argv) > 2 else "cold"
peak = 360.0
d = collections.OrderedDict()
for r in rows:
    if r["suite"] != "dense" or r["mode"] != mode:
        continue
    key = (r["tensor"], r["type"], r["k"], r["n"], r["mb"])
    impl = "llama" if r["impl"] == "llama.cpp" else "strata"
    d.setdefault(key, {}).setdefault(int(r["t"]), {})
    cur = d[key][int(r["t"])].get(impl)
    g = float(r["gbs"])
    if cur is None or g > cur[0]:
        d[key][int(r["t"])][impl] = (g, r["impl"], float(r["err"]))
print(f"{mode} L2; % of {peak:.0f} GB/s; strata = its best variant (il = interleaved 2-4 column kernel)")
print(f"{'tensor':40s} {'type':7s} {'MB':>7s} | " + " | ".join(f"T={t}: llama  strata" for t in (1, 3, 5)))
for (name, ty, k, n, mb), ts in d.items():
    cells = []
    for t in (1, 3, 5):
        c = ts.get(t, {})
        l = f"{100*c['llama'][0]/peak:4.0f}%" if "llama" in c else "    -"
        s = c.get("strata")
        sv = (f"{100*s[0]/peak:4.0f}%" + ("il" if s[1] == "strata-il" else "  ")) if s else "     - "
        cells.append(f"  {l}  {sv}")
    print(f"{name[:40]:40s} {ty:7s} {float(mb):7.2f} | " + " | ".join(cells))
