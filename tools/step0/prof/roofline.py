"""Bytes a decode/verify forward pass must read, from the GGUF tensor table (reuses gguf_peek's parsing)."""
import struct, sys, collections
BPB = {0: (4, 1), 1: (2, 1), 30: (2, 1), 8: (34, 32), 12: (144, 256), 13: (176, 256), 14: (210, 256), 23: (136, 256),
       20: (18, 32), 18: (98, 256), 21: (110, 256), 16: (66, 256), 17: (74, 256), 22: (82, 256), 29: (56, 256), 19: (50, 256)}


def rd(f, fmt): return struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))[0]
def rs(f): return f.read(rd(f, 'Q')).decode('utf-8', 'replace')


def skip(f, t):
    if t == 8: rs(f); return
    if t == 9:
        at, n = rd(f, 'I'), rd(f, 'Q')
        for _ in range(n): skip(f, at)
        return
    f.read({0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}[t])


tens = []
with open(sys.argv[1], 'rb') as f:
    f.read(4); rd(f, 'I'); nt = rd(f, 'Q'); nkv = rd(f, 'Q')
    for _ in range(nkv): rs(f); skip(f, rd(f, 'I'))
    for _ in range(nt):
        name = rs(f); nd = rd(f, 'I'); dims = [rd(f, 'Q') for _ in range(nd)]; ty = rd(f, 'I'); rd(f, 'Q')
        n = 1
        for d in dims: n *= d
        bb, be = BPB[ty]
        tens.append((name, dims, n * bb // be))
dense = expert = head = lookup = mtp = 0
for name, dims, b in tens:
    if name.startswith('blk.40.'): mtp += b; continue
    if name in ('token_embd.weight', 'per_layer_token_embd.weight'): lookup += b; continue
    if name == 'output.weight': head += b; continue
    if '_exps.' in name: expert += b; continue
    dense += b
per_expert = expert / (40 * 256)
print(f"dense trunk read every pass : {dense/1e9:5.2f} GB")
print(f"output head (full vocab)    : {head/1e9:5.2f} GB")
print(f"routed experts total        : {expert/1e9:5.2f} GB  ({per_expert/1e6:.2f} MB per expert)")
print(f"lookups (not streamed)      : {lookup/1e9:5.2f} GB;  MTP block: {mtp/1e9:.2f} GB")
BW = 360e9
for T, distinct in ((1, 8), (2, 13), (3, 17), (5, 24)):
    b = dense + head + 40 * distinct * per_expert
    print(f"verify window of {T} token(s), ~{distinct} distinct experts/layer: {b/1e9:4.2f} GB -> floor {1e3*b/BW:5.2f} ms at 360 GB/s")
