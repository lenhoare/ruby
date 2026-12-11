# Strata round budget by category (node-trace profile; kernel durations valid). Usage: budget3.py <sqlite>
import sqlite3, sys, collections
db = sqlite3.connect(sys.argv[1]); thr = 1500e3
L = [x[0] for x in db.execute("""select r.start from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on s.id=r.nameId
   where s.value like 'cudaGraphLaunch%' and r.end-r.start > ? order by r.start""", (thr,))]
t0, t1 = L[10], L[-10]; R = len(L) - 20
K = db.execute("""select s.value, k.start, k.end, k.streamId, k.gridX from CUPTI_ACTIVITY_KIND_KERNEL k
   join StringIds s on s.id=k.shortName where k.start >= ? and k.end <= ?""", (t0, t1)).fetchall()
def cat(n, gx, st):
    if n == 'native_mmvq_il_kernel' and gx == 31040: return '5 verify head (full vocab)'
    if n == 'native_q6_k_mmvq_kernel' and gx == 106299: return '6 draft head (106k vocab)'
    if n in ('native_gu_fused_kernel', 'native_down_lds_kernel', 'native_gu_multi_kernel', 'native_down_multi_kernel'): return '1 routed experts'
    if n.startswith('gr_') : return '3 hyper-connection mixing'
    if n in ('native_mmvq_il_kernel', 'native_mmvq_multi_kernel', 'b6_mmvq_rows_kernel', 'bf16_f32_mmvf_multi_kernel', 'bf16_f32_mmvf_kernel',
             'native_small_mmvq_kernel', 'native_q6_k_mmvq_kernel', 'native_q5_k_mmvq_kernel', 'native_q4_k_mmvq_kernel', 'native_iq4_xs_mmvq_kernel'):
        return '4 dense mat-vecs (attn/GDN proj, shexp, router, MTP)'
    if n.startswith('gdn_') or n.startswith('attn_') or n in ('norm_rope_kernel', 'kv_append_q8_kernel', 'block_scores_rows_kernel',
             'block_topk_reg_kernel', 'conv_residual_kernel', 'append', 'append_layers', 'gate', 'copy_indexed_kernel'): return '7 GDN + attention compute'
    if n in ('fetch_blobs_kernel', 'wait_flag_ge_kernel', 'doorbell_publish_res_kernel', 'copy_rows_from_mapped_kernel', 'add_hits_kernel',
             'rebase_ptrs_kernel', 'copy_i32_from_mapped_kernel', 'group_resident_kernel', 'route_topk_logits', 'swiglu_q8_1_entries_kernel'):
        return '2 expert routing + CPU pool'
    return '8 small glue (norms, quantize, swiglu, copies, sampling)'
agg = collections.defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
for n, a, b, st, gx in K:
    c = cat(n, gx, st); us = (b - a) / 1e3
    agg[c][0] += us; agg[c][1 if st == 25 else (2 if st == 14 else 3)] += us
tot = sum(v[0] for v in agg.values())
print(f"rounds {R};  ms per round: total | main stream 25 | MTP stream 14 | other streams")
for c in sorted(agg):
    v = agg[c]; print(f"  {c:58s} {v[0]/R/1e3:6.2f} | {v[1]/R/1e3:5.2f} | {v[2]/R/1e3:5.2f} | {v[3]/R/1e3:5.2f}")
print(f"  {'kernel sum':58s} {tot/R/1e3:6.2f}")
