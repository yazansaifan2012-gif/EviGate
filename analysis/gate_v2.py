"""EviGate v2 (frozen on the dev groups, 2026-12-10).

Grey-box tier, `make_gate(qkey="Q", tier="grey")`: a standardised logistic regression (the paper's
`fit_scorer`, C = 1, fitted on answered "fit" rows only) on four features of the stored signals,
    x = [ L,  r[qkey],  u,  t ]   with
    L = phi*, trigram localisation of the answer in its best passage sentence j*        (unchanged)
    Q = r[qkey], question overlap with sentence j* (the key is a parameter)             (unchanged)
    u = -log(EPS_U - min(lp_full, 0)),  EPS_U = 1e-3     log-surprisal of the answer; replaces mu(P) = lp_full
    t = logit(clip(ptrue, 0.01, 0.99))                    P(True) self-check on the log-odds scale (new)
score = sigmoid(w . standardise(x) + b). Both evidence-removal features (Delta_ev, Delta_ctx) are dropped.
N_PASSES = 2 forward passes after generation, log-probabilities only: one teacher-forced pass of the answer
under the passage (lp_full) and one P(True) pass (EviGate v1 used 3: passage, passage without j*, empty passage).
Optional: `make_gate(qkey, tier="grey", evidence_pass=True)` appends d_ev = lp_full - lp_abl (Delta_ev, linear,
unchanged), N_PASSES_WITH_EVIDENCE = 3; it does not change overall AURC on dev and lowers counterfactual-condition
AURC on the two Qwen backbones only. EPS_U and the clip were fixed in advance, nothing is tuned.
White-box tier, `make_gate(qkey="Q", tier="white")`: the same four features plus z = logit of the Lookback Lens
score (the paper's many_features logistic on the per-head attention ratios). The stacker is a standardised
logistic regression fitted on the fit rows with OUT-OF-FOLD z (5 folds over question groups inside the fit rows);
cal/test rows get z from a Lookback model fitted on all fit rows. Nothing is fitted or tuned on cal/test rows.
"""
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evlib as E  # noqa: E402

N_PASSES = 2                 # grey tier: lp_full, ptrue
N_PASSES_WITH_EVIDENCE = 3   # grey tier with evidence_pass=True: lp_full, lp_abl, ptrue
EPS_U = 1e-3
PT_CLIP = 0.01
GREY_FEATURES = ("L", "Q", "u", "t")
EVIDENCE_FEATURES = ("L", "Q", "u", "t", "d_ev")


def u_conf(lp_full, eps=EPS_U):
    return float(-np.log(eps - min(lp_full, 0.0)))


def logit_clip(p, c=PT_CLIP):
    p = min(max(float(p), c), 1.0 - c)
    return float(np.log(p / (1.0 - p)))


_F = {
    "L": lambda r, q: r["L"],
    "Q": lambda r, q: r[q],
    "u": lambda r, q: u_conf(r["lp_full"]),
    "t": lambda r, q: logit_clip(r["ptrue"]),
    "d_ev": lambda r, q: r["lp_full"] - r["lp_abl"],
    # variants screened on dev and NOT part of the frozen gate (kept so the screening scripts are reproducible)
    "lp_full": lambda r, q: r["lp_full"],
    "d_ctx": lambda r, q: r["lp_full"] - r["lp_null"],
    "du_ev": lambda r, q: u_conf(r["lp_full"]) - u_conf(r["lp_abl"]),
    "du_ctx": lambda r, q: u_conf(r["lp_full"]) - u_conf(r["lp_null"]),
    "u_1e-2": lambda r, q: u_conf(r["lp_full"], 1e-2),
    "u_1e-4": lambda r, q: u_conf(r["lp_full"], 1e-4),
    "ptrue": lambda r, q: r["ptrue"],
}


def features(r, qkey="Q", names=GREY_FEATURES):
    return [float(_F[n](r, qkey)) for n in names]


def _idx(rows, split):
    return {s: [i for i, x in enumerate(rows) if split[i] == s and x["answered"]] for s in ("fit", "cal", "test")}


def _place(rows, idx, parts):
    s = np.full(len(rows), -np.inf)
    for sp, vals in zip(("fit", "cal", "test"), parts):
        s[idx[sp]] = vals
    return s


def _grey_gate(qkey, names):
    def score_fn(rows, split, ctx):
        idx = _idx(rows, split)
        y = np.array([x["correct"] for x in rows], dtype=int)
        X = {sp: np.array([features(rows[i]["r"], qkey, names) for i in idx[sp]], float).reshape(len(idx[sp]), -1)
             for sp in idx}
        return _place(rows, idx, E.C.fit_scorer(X["fit"], y[idx["fit"]], [X["fit"], X["cal"], X["test"]]))
    return score_fn


def _z(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _white_gate(qkey, names, mode="stack", k_inner=5):
    def score_fn(rows, split, ctx):
        idx = _idx(rows, split)
        y = np.array([x["correct"] for x in rows], dtype=int)
        G = {sp: np.array([features(rows[i]["r"], qkey, names) for i in idx[sp]], float).reshape(len(idx[sp]), -1)
             for sp in idx}
        A = {sp: np.array([ctx["lb"][rows[i]["id"]] for i in idx[sp]], float).reshape(len(idx[sp]), -1) for sp in idx}
        yf = y[idx["fit"]]
        if mode == "concat":   # the paper's many_features logistic on the concatenated features
            X = {sp: np.hstack([G[sp], A[sp]]) for sp in idx}
            return _place(rows, idx, E.C.fit_scorer(X["fit"], yf, [X["fit"], X["cal"], X["test"]], many_features=True))
        bases = sorted({rows[i]["base_id"] for i in idx["fit"]})
        random.Random(0).shuffle(bases)
        fold = {b: j % k_inner for j, b in enumerate(bases)}
        fi = np.array([fold[rows[i]["base_id"]] for i in idx["fit"]])
        oof = np.zeros(len(yf))
        for k in range(k_inner):
            tr, te = fi != k, fi == k
            if te.sum():
                oof[te] = E.C.fit_scorer(A["fit"][tr], yf[tr], [A["fit"][te]], many_features=True)[0]
        s_cal, s_test = E.C.fit_scorer(A["fit"], yf, [A["cal"], A["test"]], many_features=True)
        X = {"fit": np.hstack([G["fit"], _z(oof)[:, None]]), "cal": np.hstack([G["cal"], _z(s_cal)[:, None]]),
             "test": np.hstack([G["test"], _z(s_test)[:, None]])}
        return _place(rows, idx, E.C.fit_scorer(X["fit"], yf, [X["fit"], X["cal"], X["test"]]))
    return score_fn


def make_gate(qkey="Q", tier="grey", evidence_pass=False, names=None, white_mode="stack"):
    """Return score_fn(rows, split, ctx) -> np.array (higher = more trusted, -inf for unanswered rows).
    qkey: key of the question-overlap signal in row["r"]. tier: "grey" (log-probabilities only) or "white"
    (adds the Lookback Lens score; needs ctx["lb"]). names / white_mode are for the screening scripts only."""
    if names is None:
        names = EVIDENCE_FEATURES if evidence_pass else GREY_FEATURES
    if tier == "grey":
        return _grey_gate(qkey, tuple(names))
    if tier == "white":
        return _white_gate(qkey, tuple(names), white_mode)
    raise ValueError(tier)
