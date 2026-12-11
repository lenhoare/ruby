import sqlite3, sys, collections
db = sqlite3.connect(sys.argv[1]); thr = 1500e3
L = [x[0] for x in db.execute("""select r.start from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on s.id=r.nameId
   where s.value like 'cudaGraphLaunch%' and r.end-r.start > ? order by r.start""", (thr,))]
t0, t1 = L[10], L[-10]; R = len(L) - 20
names = sys.argv[2].split(',')
for nm in names:
    rows = db.execute("""select k.gridX, k.gridY, k.gridZ, k.blockX, k.streamId, count(*), sum(k.end-k.start)/1e3, avg(k.end-k.start)/1e3
       from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName where s.value = ? and k.start>=? and k.end<=?
       group by k.gridX,k.gridY,k.gridZ,k.blockX,k.streamId order by 7 desc""", (nm, t0, t1)).fetchall()
    print("==", nm)
    for gx, gy, gz, bx, st, c, tot, av in rows[:14]:
        print(f"   grid {gx:6d}x{gy}x{gz} blk {bx:4d} stream {st:3d}  {c/R:5.1f}/rnd  {av:7.1f} us  {tot/R:7.1f} us/rnd")
