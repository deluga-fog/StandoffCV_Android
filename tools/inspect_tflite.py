#!/usr/bin/env python3
# Разбор .tflite без TensorFlow: читает flatbuffer напрямую.
# Использование: python3 tools/inspect_tflite.py model.tflite
import struct, sys, re

B = open(sys.argv[1], 'rb').read()
def u32(o): return struct.unpack_from('<I', B, o)[0]
def i32(o): return struct.unpack_from('<i', B, o)[0]
def u16(o): return struct.unpack_from('<H', B, o)[0]

TYPES = {0:'FLOAT32',1:'FLOAT16',2:'INT32',3:'UINT8',4:'INT64',5:'STRING',
         6:'BOOL',7:'INT16',8:'COMPLEX64',9:'INT8',10:'FLOAT64',11:'UINT64',12:'UINT32',
         13:'UINT16',14:'INT4',15:'BFLOAT16'}

def field(t, idx):
    vt = t - i32(t)
    vsize = u16(vt)
    fo = 4 + 2*idx
    if fo >= vsize: return None
    rel = u16(vt+fo)
    return t+rel if rel else None

def fint(t, idx, default=0):
    p = field(t, idx)
    if p is None: return default
    return i32(p)

def fbyte(t, idx, default=0):
    p = field(t, idx)
    return B[p] if p else default

def fvec_pos(t, idx):
    p = field(t, idx)
    if p is None: return None
    v = p + u32(p)
    return v

def vlen(v): return u32(v) if v is not None else 0
def vint(v, i): return i32(v+4+4*i)
def vtab(v, i):
    e = v+4+4*i
    return e + u32(e)
def vfloat(v, i): return struct.unpack_from('<f', B, v+4+4*i)[0]
def vlong(v, i): return struct.unpack_from('<q', B, v+4+8*i)[0]
def vstr(p):
    if p is None: return ''
    s = p + u32(p)
    return B[s+4:s+4+u32(s)].decode('utf8','replace')

root = u32(0)
print(f"schema_version      : {fint(root,0,1)}")
print(f"description         : {vstr(field(root,3))!r}")

# ---- subgraph ----
sg_list = fvec_pos(root, 2)
nsg = vlen(sg_list)
print(f"subgraphs           : {nsg}")
sg = vtab(sg_list, 0)

tens_v = fvec_pos(sg, 0); nten = vlen(tens_v)
ins_v  = fvec_pos(sg, 1)
outs_v = fvec_pos(sg, 2)
ops_v  = fvec_pos(sg, 3); nops = vlen(ops_v)
print(f"tensors={nten} operators={nops} name={vstr(field(sg,4))!r}")

def tensor(i):
    return vtab(tens_v, i)

def tinfo(i):
    t = tensor(i)
    typ = fbyte(t, 1, 0)
    sp = fvec_pos(t, 0)
    shape = [vint(sp, k) for k in range(vlen(sp))] if sp else []
    name = vstr(field(t, 3))
    q = field(t, 4)
    scale, zp = [], []
    if q:
        qt = q + u32(q)
        sv = fvec_pos(qt, 2); zv = fvec_pos(qt, 3)
        if sv: scale = [vfloat(sv, k) for k in range(vlen(sv))]
        if zv: zp = [vlong(zv, k) for k in range(vlen(zv))]
    return typ, shape, name, scale, zp

def fmt(i):
    typ, shape, name, sc, zp = tinfo(i)
    s = f"{TYPES.get(typ,typ)} {shape}"
    if sc: s += f" scale={sc[0]:.6g} zp={zp[0] if zp else None}"
    return s + f"  name={name!r}"

print("\n--- INPUTS ---")
for k in range(vlen(ins_v)):
    ti = vint(ins_v, k)
    print(f"  tensor[{ti}]: {fmt(ti)}")

print("\n--- OUTPUTS ---")
for k in range(vlen(outs_v)):
    ti = vint(outs_v, k)
    _, shape, _, sc, _ = tinfo(ti)
    print(f"  tensor[{ti}]: {fmt(ti)}")

# ---- operator codes ----
oc_v = fvec_pos(root, 1)
codes = []
for k in range(vlen(oc_v)):
    oc = vtab(oc_v, k)
    dep = fbyte(oc, 0, 0)
    custom = vstr(field(oc, 1))
    bc = fint(oc, 3, dep)
    ver = fint(oc, 2, 1)
    codes.append((bc, custom, ver))

names = {}
try:
    hdr = open(sys.argv[2], 'r', errors='replace').read()
    for m in re.finditer(r'^\s*(?:kTfLiteBuiltin)?([A-Za-z0-9_]+)\s*=\s*(\d+)', hdr, re.M):
        names[int(m.group(2))] = m.group(1)
except Exception as e:
    pass

from collections import Counter
cnt = Counter()
for k in range(nops):
    op = vtab(ops_v, k)
    cidx = fint(op, 0, 0)
    if cidx < len(codes):
        bc, custom, ver = codes[cidx]
        cnt[(names.get(bc, f"op{bc}") if not custom else "CUSTOM:"+custom)] += 1
print(f"\n--- OPS ({len(cnt)} видов) ---")
for n, c in cnt.most_common():
    print(f"  {n:28s} x{c}")

# ---- что идёт прямо перед выходом ----
out_t = vint(outs_v, 0)
print(f"\n--- операторы, пишущие в выходной тензор[{out_t}] ---")
for k in range(nops):
    op = vtab(ops_v, k)
    ov = fvec_pos(op, 2)
    if ov is None: continue
    if any(vint(ov, j) == out_t for j in range(vlen(ov))):
        cidx = fint(op, 0, 0)
        bc, custom, ver = codes[cidx]
        iv = fvec_pos(op, 1)
        print(f"  op = {names.get(bc, bc) if not custom else custom} (v{ver})")
        for j in range(vlen(iv)):
            ti = vint(iv, j)
            typ, shape, name, sc, zp = tinfo(ti)
            # если это константа — попробуем вытащить значения
            buf = fint(tensor(ti), 2, 0)
            extra = ""
            bv = fvec_pos(root, 4)
            if buf < vlen(bv):
                bt = vtab(bv, buf)
                data_p = field(bt, 0)
                if data_p is not None and typ in (0,9,3):
                    dv = data_p + u32(data_p); n = u32(dv)
                    if typ == 0 and n <= 64:
                        extra = "  values=" + str([round(vfloat(dv,i),4) for i in range(n)])
                    elif n <= 16:
                        extra = "  bytes=" + str(list(B[dv+4:dv+4+n]))
            print(f"     in tensor[{ti}]: {TYPES.get(typ,typ)} {shape}{extra}")
