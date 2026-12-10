"""Robustness check: question groups that share a passage are merged into one cluster before cross-fitting,
so no passage appears in both the calibration pool and the tested fold."""
import sys, json, time
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from final_common2 import *
from pathlib import Path
E.CACHE = Path(os.path.dirname(os.path.abspath(__file__))) / "_cache_merged"
five = lambda q: (lambda r, row: [r["L"], r["lp_full"] - r["lp_abl"], r["lp_full"] - r["lp_null"], r["lp_full"], r[q]])
M = {"EviGate": "CERA", "EviGate-R": E.logit_gate(five("Q2")), "Lookback Lens": "Lookback Lens", "SC-Gen": "SC-Gen", "Semantic Entropy": "Semantic Entropy"}
BL = ["Lookback Lens", "SC-Gen", "Semantic Entropy"]
par = {}
def find(a):
    while par.setdefault(a, a) != a:
        par[a] = par[par[a]]; a = par[a]
    return a
first = {}
for i in E.SRC:
    b = i["base_id"]; find(b)
    c = i["context"]
    if c in first: par[find(b)] = find(first[c])
    else: first[c] = b
OUT = {}; t0 = time.time()
for tag in (sys.argv[1:] or E.MODELS):
    prepare(tag); d = E.load(tag)
    for x in d["S"] + d["T"]:
        x["base_id"] = find(x["base_id"])
    pairs = [(f"{p}: EviGate - {b}", ("EviGate", s), (b, s)) for p, s in (("MSA", "src"), ("Gulf", "tgt")) for b in BL]
    pairs += [(f"{p}: EviGate-R - EviGate", ("EviGate-R", s), ("EviGate", s)) for p, s in (("MSA", "src"), ("Gulf", "tgt"))]
    r = E.dialect_protocol(tag, M, groups="all", n_boot=1000, aurc_pairs=pairs)
    OUT[tag] = dict(n_groups=r["n_groups"], aurc=r["aurc"], aurc_pairs=r["aurc_pairs"],
                    uar_diff={k: v["uar_diff"] for k, v in r["metrics"].items()}, gc_diff={k: v["gc_diff"] for k, v in r["metrics"].items()})
    json.dump(OUT, open(f"merged_{'_'.join(sys.argv[1:]) or 'all'}.json", "w"), indent=1)
    print(tag, r["n_groups"], round(time.time() - t0), flush=True)
