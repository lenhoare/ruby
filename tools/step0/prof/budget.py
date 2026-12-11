# Per-kernel budget of Strata's decode round from a node-trace nsys sqlite (kernel durations are valid under node trace;
# idle/gaps are not). Window: between the 10th and the last-10th big verify-graph launch; rounds = launches in it.
import sqlite3, sys, collections
db = sqlite3.connect(sys.argv[1]); thr = float(sys.argv[2]) if len(sys.argv) > 2 else 1500e3
L = db.execute("""select r.start from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on s.id=r.nameId
   where s.value like 'cudaGraphLaunch%' and r.end-r.start > ? order by r.start""", (thr,)).fetchall()
L = [x[0] for x in L]; t0, t1 = L[10], L[-10]; rounds = len(L) - 20
K = db.execute("""select s.value, k.start, k.end, k.streamId, k.gridX, k.gridY, k.gridZ, k.blockX from CUPTI_ACTIVITY_KIND_KERNEL k
   join StringIds s on s.id=k.shortName where k.start >= ? and k.end <= ?""", (t0, t1)).fetchall()
agg = collections.defaultdict(lambda: [0, 0.0, set(), set()])
for n, a, b, st, gx, gy, gz, bx in K:
    e = agg[n]; e[0] += 1; e[1] += (b - a) / 1e3; e[2].add(st); e[3].add((gx, gy, gz, bx))
# busy union per round, and per stream
iv = sorted((a, b) for _, a, b, *_ in K); busy = 0; ce = 0
for a, b in iv:
    if a > ce: busy += b - a; ce = b
    elif b > ce: busy += b - ce; ce = b
print(f"window {(t1-t0)/1e6:.0f} ms, rounds {rounds}, period {(t1-t0)/1e6/rounds:.2f} ms, busy union {busy/1e6/rounds:.2f} ms/round, kernel sum {sum(e[1] for e in agg.values())/1e3/rounds:.2f} ms/round")
for n, (c, us, st, gr) in sorted(agg.items(), key=lambda kv: -kv[1][1]):
    if us / rounds < 5: continue
    print(f"{us/rounds:8.1f} us/rnd {c/rounds:6.1f} calls/rnd {us/c:7.1f} us/call  streams {sorted(st)}  {n[:70]}  grids {sorted(gr)[:3]}")
