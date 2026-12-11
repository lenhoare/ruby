import sqlite3, re, sys, collections
db = sqlite3.connect(sys.argv[1]); c = db.cursor()
tabs = {r[0] for r in c.execute("select name from sqlite_master where type='table'")}
names = dict(c.execute("select id, value from StringIds"))
K = c.execute("select start, end, shortName from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
M = c.execute("select start, end, bytes, copyKind from CUPTI_ACTIVITY_KIND_MEMCPY order by start").fetchall()
t_end = max(e for _, e, _ in K)
win = float(sys.argv[2]) * 1e6  # ns
t0 = t_end - win
kk = [(s, e, n) for s, e, n in K if s >= t0]
# GPU busy = union of kernel intervals
busy = 0; cur_s = cur_e = None
for s, e, _ in kk:
    if cur_e is None or s > cur_e:
        if cur_e is not None: busy += cur_e - cur_s
        cur_s, cur_e = s, e
    else:
        cur_e = max(cur_e, e)
busy += cur_e - cur_s
print(f"decode window {win/1e6:.0f} ms: {len(kk)} kernels, GPU busy {busy/1e6:.0f} ms ({100*busy/win:.0f}%), idle {(win-busy)/1e6:.0f} ms")
agg = collections.Counter(); cnt = collections.Counter()
for s, e, n in kk:
    nm = re.sub(r"<.*", "", names.get(n, str(n)))
    agg[nm] += e - s; cnt[nm] += 1
for nm, t in agg.most_common(22):
    print(f"{100*t/busy:5.1f}%  {t/1e6:7.1f} ms  n={cnt[nm]:6d}  avg {t/cnt[nm]/1e3:6.1f} us  {nm}")
mm = [(s, e, b, k) for s, e, b, k in M if s >= t0]
h2d = [(s, e, b) for s, e, b, k in mm if k == 1]
hb = sum(b for _, _, b in h2d); ht = sum(e - s for s, e, _ in h2d)
print(f"H2D in window: {len(h2d)} copies, {hb/1e9:.2f} GB, {ht/1e6:.0f} ms of copy time, {hb/max(ht,1):.1f} GB/s while copying")
