import csv, sys, re
def load(p):
    return list(csv.DictReader(open(p, encoding="utf-8")))
k = load(r"C:\dev\infer\tools\step0\prof\k_cuda_gpu_kern_sum.csv")
tot = sum(float(r["Total Time (ns)"]) for r in k)
print(f"kernels: {len(k)} names, total GPU kernel time {tot/1e6:.1f} ms")
for r in k[:28]:
    n = re.sub(r"\(.*", "", r["Name"])[:70]
    print(f'{float(r["Time (%)"]):5.1f}%  {float(r["Total Time (ns)"])/1e6:8.1f} ms  n={int(r["Instances"]):7d}  avg {float(r["Avg (ns)"])/1e3:7.1f} us  {n}')
m = load(r"C:\dev\infer\tools\step0\prof\m_cuda_gpu_mem_time_sum.csv")
print("--- memory ops")
for r in m:
    print(f'{float(r["Total Time (ns)"])/1e6:8.1f} ms  n={int(r["Count"]):7d}  {r["Operation"]}')
