"""Bootstrap p-values (2,000 group resamples) for the main cross-fitted AURC comparisons and Holm's correction."""
import sys, json, time
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from final_common2 import *
five = lambda q: (lambda r, row: [r["L"], r["lp_full"] - r["lp_abl"], r["lp_full"] - r["lp_null"], r["lp_full"], r[q]])
M = {"EviGate": "CERA", "EviGate-R": E.logit_gate(five("Q2")), "Lookback Lens": "Lookback Lens", "SC-Gen": "SC-Gen", "Semantic Entropy": "Semantic Entropy"}
OUT = {}
for tag in (sys.argv[1:] or E.MODELS):
    t0 = time.time(); prepare(tag)
    pairs = [(f"{p}: EviGate - {b}", ("EviGate", s), (b, s)) for p, s in (("MSA", "src"), ("Gulf", "tgt")) for b in ("SC-Gen", "Semantic Entropy", "Lookback Lens")]
    pairs += [(f"{p}: EviGate-R - EviGate", ("EviGate-R", s), ("EviGate", s)) for p, s in (("MSA", "src"), ("Gulf", "tgt"))]
    r = E.dialect_protocol(tag, M, groups="all", n_boot=200, aurc_pairs=pairs, n_boot_aurc=2000)
    OUT[tag] = dict(aurc=r["aurc"], aurc_pairs=r["aurc_pairs"])
    json.dump(OUT, open(f"holm_{'_'.join(sys.argv[1:]) or 'all'}.json", "w"), indent=1)
    print(tag, round(time.time() - t0), flush=True)
