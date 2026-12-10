"""Final design after the held-out check (2026-12-10).
Rule applied: keep only the changes that replicated on the held-out confirm groups. The dialect-robust overlap
psi_r replicated (coverage loss removed); the redesigned scorer (log-surprisal, P(True), no removal passes) did
not improve held-out AURC, so the paper's original five-signal scorer is kept.
EviGate = logistic on [phi*, Delta_ev, Delta_ctx, mu(P), psi_r];  EviGate-TF = phi* * sigmoid(Delta_ev) * (1 + psi_r) / 2."""
import os
import sys, re, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evlib as E, psi_robust as PR, gate_v2 as G
PR.build()
sig = lambda z: 1 / (1 + np.exp(-z))

def prepare(tag):
    psi = lambda q, inst, r: PR.psi_robust(q, inst["context"], r.get("support_sentence"), r["answer"]) if "support_sentence" in r else 0.0
    E.add_feature(tag, "Q2", lambda inst, r, row: psi(inst["question"], inst, r))
    E.add_feature(tag, "Qor", lambda inst, r, row: psi(inst.get("question_msa", inst["question"]) if row["id"].endswith("#tgt") else inst["question"], inst, r))
    E.add_feature(tag, "Q0", lambda inst, r, row: r.get("Q", 0.0))

five = lambda q: (lambda r, row: [r["L"], r["lp_full"] - r["lp_abl"], r["lp_full"] - r["lp_null"], r["lp_full"], r[q]])
MAIN = {
    "EviGate": E.logit_gate(five("Q2")),
    "EviGate-TF": E.fixed_gate(lambda r, row: r["L"] * sig(r["lp_full"] - r["lp_abl"]) * (0.5 + 0.5 * r["Q2"])),
    "EviGate plain": "CERA", "EviGate-TF plain": "CERA (training-free)",
    "Lookback Lens": "Lookback Lens", "SC-Gen": "SC-Gen", "Semantic Entropy": "Semantic Entropy",
}
ABL = {
    "w/o overlap": "CERA w/o question alignment",
    "w/o removal passes": E.logit_gate(lambda r, row: [r["L"], r["lp_full"], r["Q2"]]),
    "w/o localisation": "CERA w/o sentence localisation",
    "w/o normalisation": "CERA w/o Arabic normalisation",
    "phi* only": E.fixed_gate(lambda r, row: r["L"]),
    "redesigned scorer": G.make_gate("Q2"),
}
ORACLE = {"EviGate oracle": E.logit_gate(five("Qor"))}
WHITE = {"EviGate+LL": G.make_gate("Q2", "white", names=("L", "d_ev", "d_ctx", "lp_full", "Q"))}

MARKERS = set("شو وين منو شلون ليش اللي انولد انولدت توفى سوّوا سووا طلع طلعت خذ خذت بدا بدت صار صارت الحين "
              "وايد لين ويا عشان يحطون لقوا عيال".split())
tok = lambda s: re.findall(r"[\w؀-ۿ]+", s)
MARKER_IDS = {i["id"] for i in E.TGT if any(t in MARKERS for t in tok(i["question"]))}
