import json, sys
from collections import defaultdict
d = json.load(open(sys.argv[1]))
ev = [e for e in d["traceEvents"] if e.get("ph")=="X" and e.get("cat")=="cpu_op"]
t0 = min(e["ts"] for e in ev)
ev.sort(key=lambda e:(e["ts"], -e["dur"]))
# exclusive time per event via stack
excl = []
stack=[]
for e in ev:
    while stack and e["ts"] >= stack[-1]["end"]: stack.pop()
    e["end"]=e["ts"]+e["dur"]; e["child"]=0.0
    if stack: stack[-1]["child"] += e["dur"]
    stack.append(e)
def cat(n):
    if "overrideable" in n: return "NPU conv call (pack/wait/unpack/dispatch)"
    if "mkldnn_convolution" in n or n=="aten::convolution_backward": return "CPU conv (oneDNN)"
    if "batch_norm" in n: return "BatchNorm"
    if "leaky" in n or "relu" in n: return "activation"
    if "cat" in n or "upsample" in n or "slice" in n or "narrow" in n: return "cat / resize"
    if "max_pool" in n: return "max-pool"
    if "adam" in n.lower() or "Optimizer" in n or "lerp" in n or "addc" in n: return "optimizer"
    if "copy" in n or "_to_copy" in n or "clone" in n or "contiguous" in n: return "copies"
    return "other (elementwise, autograd, loss math)"
ranges = [("generator fwd",0,float(sys.argv[2])),("loss fwd (VGG)",float(sys.argv[2]),float(sys.argv[3])),("backward",float(sys.argv[3]),1e9)]
tab = {r[0]:defaultdict(float) for r in ranges}
for e in ev:
    ex = (e["dur"]-e["child"])/1e3
    ts = (e["ts"]-t0)/1e3
    for name,lo,hi in ranges:
        if lo <= ts < hi: tab[name][cat(e["name"])] += ex
cats = sorted({c for t in tab.values() for c in t}, key=lambda c:-sum(t.get(c,0) for t in tab.values()))
print(f"{'':44s}" + "".join(f"{r[0]:>16s}" for r in ranges) + f"{'total':>9s}")
for c in cats:
    vals=[tab[r[0]].get(c,0) for r in ranges]
    print(f"{c:44s}" + "".join(f"{v:16.1f}" for v in vals) + f"{sum(vals):9.1f}")
vals=[sum(tab[r[0]].values()) for r in ranges]
print(f"{'TOTAL':44s}" + "".join(f"{v:16.1f}" for v in vals) + f"{sum(vals):9.1f}")
