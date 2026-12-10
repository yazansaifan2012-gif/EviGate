"""Final evaluation. EviGate = the paper's gate (plain overlap psi). EviGate-R = the same gate with the
dialect-robust overlap psi_r (label-free rare-word rule, frozen on dev). EviGate+LL = white-box stack of the
EviGate signals with the Lookback Lens score. Baseline scores are cached in float64."""
import os
import sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from final_common2 import *
groups = sys.argv[1]
five = lambda q: (lambda r, row: [r["L"], r["lp_full"] - r["lp_abl"], r["lp_full"] - r["lp_null"], r["lp_full"], r[q]])
M = {
    "EviGate": "CERA", "EviGate-TF": "CERA (training-free)",
    "EviGate-R": E.logit_gate(five("Q2")),
    "EviGate-R-TF": E.fixed_gate(lambda r, row: r["L"] * sig(r["lp_full"] - r["lp_abl"]) * (0.5 + 0.5 * r["Q2"])),
    "Lookback Lens": "Lookback Lens", "SC-Gen": "SC-Gen", "Semantic Entropy": "Semantic Entropy",
    "w/o overlap": "CERA w/o question alignment", "w/o removal passes": "CERA w/o counterfactual passes",
    "w/o localisation": "CERA w/o sentence localisation", "w/o normalisation": "CERA w/o Arabic normalisation",
    "phi* only": E.fixed_gate(lambda r, row: r["L"]),
    "redesigned scorer": G.make_gate("Q0"), "redesigned scorer-R": G.make_gate("Q2"),
    "EviGate+LL": G.make_gate("Q0", "white", names=("L", "d_ev", "d_ctx", "lp_full", "Q")),
}
BL = ["Lookback Lens", "SC-Gen", "Semantic Entropy"]
t0 = time.time(); OUT = {}
for tag in E.MODELS:
    prepare(tag)
    cmp_ = [("EviGate", b) for b in BL + ["phi* only", "EviGate-TF", "w/o removal passes", "redesigned scorer", "EviGate-R"]] + [("EviGate+LL", "Lookback Lens"), ("EviGate+LL", "EviGate")]
    a = E.msa_protocol(tag, M, groups=groups, compare=cmp_)
    print(tag, "msa", round(time.time() - t0), flush=True)
    pairs = [(f"MSA: EviGate - {b}", ("EviGate", "src"), (b, "src")) for b in BL + ["w/o removal passes", "redesigned scorer", "EviGate-TF", "w/o overlap"]]
    pairs += [(f"MSA: EviGate-R - {b}", ("EviGate-R", "src"), (b, "src")) for b in ["EviGate"] + BL]
    pairs += [(f"MSA: EviGate+LL - {b}", ("EviGate+LL", "src"), (b, "src")) for b in ["Lookback Lens", "EviGate"]]
    pairs += [(f"Gulf: EviGate-R - {b}", ("EviGate-R", "tgt"), (b, "tgt")) for b in ["EviGate"] + BL]
    pairs += [(f"Gulf: EviGate - {b}", ("EviGate", "tgt"), (b, "tgt")) for b in BL]
    pairs += [("Gulf: EviGate+LL - Lookback Lens", ("EviGate+LL", "tgt"), ("Lookback Lens", "tgt"))]
    pairs += [(f"{m}: Gulf - MSA", (m, "tgt"), (m, "src")) for m in ["EviGate", "EviGate-TF", "EviGate-R", "EviGate+LL"] + BL]
    Md = {k: v for k, v in M.items() if k != "EviGate+LL"}
    pairs = [p for p in pairs if all(x[0] in Md for x in p[1:])]
    b = E.dialect_protocol(tag, Md, groups=groups, n_boot=1000, aurc_pairs=pairs, subset={"marker": MARKER_IDS})
    print(tag, "dialect", round(time.time() - t0), flush=True)
    d = E.load(tag)
    extra = dict(psi={k: E.psi_stats(tag, k, groups) for k in ("Q", "Q2")},
                 backbone_by_condition={c: dict(src=float(np.mean([x["err"] for x in d["S"] if x["condition"] == c and E.in_groups(x["base_id"], groups)])),
                                                tgt=float(np.mean([y["err"] for x, y in zip(d["S"], d["T"]) if x["condition"] == c and E.in_groups(x["base_id"], groups)]))) for c in E.CONDS})
    OUT[tag] = dict(msa=a, dia=b, extra=extra)
    json.dump(OUT, open(f"final3_{groups}.json", "w"))
print("done", round(time.time() - t0))
