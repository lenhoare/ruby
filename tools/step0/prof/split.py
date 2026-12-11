"""Timeline split of a Strata decode profile (nsys sqlite): where a round's time goes.
usage: split.py <profile.sqlite> [window_ms]"""
import sqlite3, sys, re, collections

db = sys.argv[1]
W = float(sys.argv[2]) * 1e6 if len(sys.argv) > 2 else 3.9e9
c = sqlite3.connect(db)
names = dict(c.execute("select id, value from StringIds"))
K = c.execute("select start, end, shortName, streamId from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
t_end = max(k[1] for k in K); t0 = t_end - W
kk = [(max(s, t0), e, re.sub(r"<.*", "", names.get(n, str(n))), st) for s, e, n, st in K if e > t0]

# shares of the window (a round count from the profile alone is unreliable: rounds differ in which kernels run)
rounds = W / 1e6 / 100   # per() below then gives % of the window
print(f"{db}: window {W/1e6:.0f} ms; figures are % of the window")
# concurrency levels and idle gaps (any stream)
ev = []
for s, e, n, st in kk: ev += [(s, 1, st), (e, -1, st)]
ev.sort()
active = collections.Counter(); last = t0; lvl = collections.Counter(); gaps = []
for t, d, st in ev:
    n = sum(active.values()); dt = t - last
    lvl[min(n, 2)] += dt
    if n == 0 and dt > 0: gaps.append((last, t))
    active[st] += d; last = t
per = lambda x: x / rounds / 1e6
print(f"  GPU idle {per(lvl[0]):.2f}  one stream {per(lvl[1]):.2f}  2+ streams {per(lvl[2]):.2f} %")
big = [(a, b) for a, b in gaps if b - a >= 1e6]
small = sum(b - a for a, b in gaps if b - a < 1e6)
print(f"  idle in gaps >= 1 ms: {per(sum(b-a for a,b in big)):.2f}% ({len(big)} gaps, mean {sum(b-a for a,b in big)/max(len(big),1)/1e6:.2f} ms); smaller gaps {per(small):.2f}")

# host graph launches: every one in the window, and the ones inside the big gaps
R = c.execute("select start, end, nameId from CUPTI_ACTIVITY_KIND_RUNTIME where start >= ? order by start", (t0,)).fetchall()
gl = [(s, e) for s, e, nid in R if names.get(nid, "").startswith("cudaGraphLaunch")]
d = sorted(e - s for s, e in gl)
q = lambda p: d[min(len(d) - 1, int(p * len(d)))] / 1e6
print(f"  cudaGraphLaunch: n={len(d)}  p10 {q(.1):.3f}  p50 {q(.5):.3f}  p90 {q(.9):.3f}  max {d[-1]/1e6:.3f} ms")
big_launch = [e - s for s, e in gl if e - s >= 0.5e6]
print(f"  launches >= 0.5 ms: n={len(big_launch)} ({len(big_launch)/rounds:.2f} per 1% of window), mean {sum(big_launch)/max(len(big_launch),1)/1e6:.2f} ms")
inside = 0
gi = 0
for s, e in gl:
    while gi < len(big) and big[gi][1] < s: gi += 1
    if gi < len(big): inside += max(0, min(e, big[gi][1]) - max(s, big[gi][0]))
print(f"  share of the big gaps spent inside cudaGraphLaunch: {100*inside/max(sum(b-a for a,b in big),1):.0f}%")
w = sorted(e - s for s, e, n, st in kk if n == "wait_flag_ge_kernel")
if w:
    print(f"  wait_flag_ge (GPU waiting on the CPU pool): p50 {w[len(w)//2]/1e3:.1f} us p99 {w[int(.99*len(w))]/1e3:.1f} us; over 20 us: {per(sum(x for x in w if x > 20e3)):.3f}%")



