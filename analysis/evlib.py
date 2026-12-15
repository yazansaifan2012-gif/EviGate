"""Shared, leak-free evaluation harness for the EviGate paper (import this, do not copy it).

Data: MSA and Gulf runs of three backbones over the paired benchmark (1,025 question groups,
1,875 instances per variety). Every protocol below is the one used in the paper.

    import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import evlib as E

Core objects
    E.MODELS = ["Qwen7B", "ALLaM7B", "Qwen14B"]
    d = E.load(tag)             -> dict with
        d["S"]: list of MSA rows, d["T"]: list of Gulf rows aligned to d["S"] (same item, same index)
        row = dict(id, base_id, source, condition, answerable, answered, correct, err, override, r)
        row["r"] = stored signals of the run:  answer, self_abstain, L (= phi*, trigram localisation),
            L_raw, support_sentence (index j*), n_sentences, n_answer_tokens, lp_full (= mu(P)),
            lp_abl (= mu(P without j*)), lp_null (= mu(empty)), sum_full, sum_abl, sum_null,
            ptrue (P(True), one extra pass), se (semantic entropy, 10 samples), se_clusters, samples,
            Q (= psi, question overlap; present only when answered with a support sentence), Q_raw
        E.inst(row) -> the benchmark instance (question, context, golds, question_msa for Gulf rows...)
        d["lb"]: Lookback Lens attention features by row id, d["judge"]: SC-Gen sufficiency labels
    E.C  -> the paper's code module cera_arqa.py (split_sentences, ar_tokens, normalize_ar,
            ar_stopwords, question_alignment, support_score, aurc, crc_threshold, fit_scorer ...)

Gates
    A method is either the NAME of a gate in the paper's code ("CERA" = EviGate, "CERA (training-free)",
    "CERA w/o question alignment", "CERA w/o counterfactual passes", "CERA w/o sentence localisation",
    "Lookback Lens", "SC-Gen", "Semantic Entropy") or a score function
        score_fn(rows, split, ctx) -> np.array over rows (higher = more trusted; -inf if not answered)
    where split[i] in {"fit", "cal", "test"} and ONLY "fit" rows may be used for fitting.
    Builders:  E.logit_gate(feat_fn, many_features=False)   feat_fn(r, row) -> list of floats
               E.fixed_gate(fn)                              fn(r, row) -> float (training-free)
    New per-row signals: E.add_feature(tag, key, fn) with fn(inst, r, row) -> float, stored as r[key]
    for every answered row of both varieties (use a NEW key; never overwrite stored keys).

Protocols (both accept groups="dev" | "confirm" | "all"; see the discipline note)
    E.msa_protocol(tag, methods, groups, seeds=5, compare=[("A","B"), ...])
        25/25/50 fit/cal/test split of question groups, 5 seeds: AURC (all, per condition), GC and UAR
        at alpha 0.05 and 0.10, per-condition rates; optional paired group bootstrap of AURC(A)-AURC(B)
        on the seed-0 test split.
    E.dialect_protocol(tag, methods, groups, seeds=5, n_boot=1000, aurc_pairs=[...])
        5-fold cross-fitting over question groups: gates are fitted and calibrated on MSA rows of the other
        folds only, then the held-out fold is gated with its MSA and with its Gulf questions.
        Returns per method and alpha: uar_src, uar_tgt, uar_diff, gc_src, gc_tgt, gc_diff (point, lo, hi),
        cross-fitted AURC per variety, and optional paired AURC bootstraps
        aurc_pairs=[(label, (method1, "src"|"tgt"), (method2, "src"|"tgt")), ...].
    E.psi_stats(tag, key="Q", groups) -> mean of a per-row signal on MSA and Gulf rows of the same items.

Discipline (binding): question groups are split once, 50/50 and stratified by source, into "dev" and
"confirm". ALL exploration, tuning and selection uses groups="dev" only. groups="confirm" and
groups="all" are run by the lead only, once, on the frozen design. Do not look at them.
"""
import os
import importlib.util
import pickle
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

U = Path(os.environ.get("CERA_ROOT", Path(__file__).resolve().parent.parent))  # repository root with runs and data
HERE = Path(__file__).resolve().parent
CACHE = HERE / "_cache"
CACHE.mkdir(exist_ok=True)
_spec = importlib.util.spec_from_file_location("cera_arqa", U / "cera_arqa.py")
C = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(C)

RUNS = U / "runs"
SRC = C.read_jsonl(U / "data" / "benchmark.jsonl")
TGT = C.read_jsonl(U / "data_gulf" / "benchmark_gulf.jsonl")
MODELS = ["Qwen7B", "ALLaM7B", "Qwen14B"]
CONDS = ["original", "ablated", "counterfactual", "unanswerable"]
ALPHAS = [0.05, 0.10]
INST_S = {i["id"]: i for i in SRC}
INST_T = {i["id"] + "#tgt": i for i in TGT}
BASELINES = ["CERA", "CERA w/o question alignment", "CERA w/o counterfactual passes",
             "CERA w/o sentence localisation", "CERA w/o Arabic normalisation", "CERA (training-free)",
             "Semantic Entropy", "SC-Gen", "Lookback Lens"]


def inst(row):
    return INST_T[row["id"]] if row["id"].endswith("#tgt") else INST_S[row["id"]]


def _dev_bases():
    by_src = defaultdict(set)
    for i in SRC:
        by_src[i["source"]].add(i["base_id"])
    dev = set()
    rng = random.Random(20261210)
    for src, bases in sorted(by_src.items()):
        b = sorted(bases)
        rng.shuffle(b)
        dev |= set(b[: len(b) // 2])
    return dev


DEV = _dev_bases()


def in_groups(base_id, groups):
    if groups == "all":
        return True
    if groups == "dev":
        return base_id in DEV
    if groups == "confirm":
        return base_id not in DEV
    raise ValueError(groups)


_LOADED = {}


def load(tag):
    if tag in _LOADED:
        return _LOADED[tag]
    res_s = {r["id"]: r for r in C.read_jsonl(RUNS / tag / "results.jsonl")}
    res_t = {r["id"]: r for r in C.read_jsonl(RUNS / f"{tag}_gulf" / "results.jsonl")}
    lb = {r["id"]: r["feat"] for r in C.read_jsonl(RUNS / tag / "lookback.jsonl")}
    lb.update({r["id"] + "#tgt": r["feat"] for r in C.read_jsonl(RUNS / f"{tag}_gulf" / "lookback.jsonl")})
    judge = {r["id"]: r for r in C.read_jsonl(RUNS / "judge.jsonl")}
    judge.update({r["id"] + "#tgt": r for r in C.read_jsonl(RUNS / "judge_gulf.jsonl")})
    S = C.label_instances(SRC, res_s)
    Tr = C._tagged_rows(TGT, res_t, "#tgt")
    for x in S + Tr:
        x["r"] = dict(x["r"])
    pos = {x["id"]: i for i, x in enumerate(S)}
    T = [None] * len(S)
    for x in Tr:
        T[pos[x["id"][:-4]]] = x
    assert all(t is not None for t in T)
    d = dict(tag=tag, S=S, T=T, lb=lb, judge=judge, pos=pos)
    _LOADED[tag] = d
    return d


def add_feature(tag, key, fn):
    """Store fn(inst, r, row) as r[key] on every answered row (both varieties)."""
    d = load(tag)
    for x in d["S"] + d["T"]:
        if x["answered"]:
            x["r"][key] = float(fn(inst(x), x["r"], x))


# ---------------------------------------------------------------------------------------------- gates
def _place(rows, split, parts):
    idx = {s: [i for i, x in enumerate(rows) if split[i] == s and x["answered"]] for s in ("fit", "cal", "test")}
    s = np.full(len(rows), -np.inf)
    for sp, vals in zip(("fit", "cal", "test"), parts):
        s[idx[sp]] = vals
    return s


def logit_gate(feat_fn, many_features=False):
    """Standardised logistic regression on feat_fn(r, row), fitted on answered 'fit' rows only."""
    def score_fn(rows, split, ctx):
        idx = {s: [i for i, x in enumerate(rows) if split[i] == s and x["answered"]] for s in ("fit", "cal", "test")}
        y = np.array([x["correct"] for x in rows], dtype=int)
        X = {sp: np.array([feat_fn(rows[i]["r"], rows[i]) for i in idx[sp]], dtype=float).reshape(len(idx[sp]), -1)
             for sp in idx}
        parts = C.fit_scorer(X["fit"], y[idx["fit"]], [X["fit"], X["cal"], X["test"]], many_features=many_features)
        return _place(rows, split, parts)
    return score_fn


def fixed_gate(fn):
    def score_fn(rows, split, ctx):
        return np.array([fn(x["r"], x) if x["answered"] else -np.inf for x in rows], dtype=float)
    return score_fn


def _scores(d, rows, split, methods, cache_key):
    names = [v for v in methods.values() if isinstance(v, str)]
    base = {}
    if names:
        f = CACHE / (cache_key + ".pkl") if cache_key else None
        if f is not None and f.exists():
            base = pickle.loads(f.read_bytes())
        else:
            base = C.method_scores(rows, split, d["judge"], d["lb"])
            if f is not None:
                f.write_bytes(pickle.dumps({k: np.asarray(v, dtype=np.float64) for k, v in base.items()}))
        base = {k: np.asarray(v, dtype=float) for k, v in base.items()}
    ctx = dict(lb=d["lb"], judge=d["judge"], tag=d["tag"])
    return {name: (base[v] if isinstance(v, str) else np.asarray(v(rows, split, ctx), dtype=float))
            for name, v in methods.items()}


# ---------------------------------------------------------------------------------------------- MSA protocol
def msa_protocol(tag, methods, groups="dev", seeds=5, alphas=ALPHAS, compare=(), n_boot=2000, keep=None,
                 variety="src", n_fit=None):
    """methods: {display name: baseline name or score_fn}. keep: optional set of MSA instance ids to restrict to.
    variety="src" evaluates MSA rows (the paper's protocol)."""
    d = load(tag)
    rows = [x for x in d["S"] if in_groups(x["base_id"], groups) and (keep is None or x["id"] in keep)]
    err = np.array([x["err"] for x in rows])
    ans = np.array([x["answered"] for x in rows])
    cond = np.array([x["condition"] for x in rows])
    corr = np.array([x["correct"] for x in rows])
    ovr = np.array([x["override"] for x in rows])
    ansable = np.array([x["answerable"] for x in rows])
    per = defaultdict(lambda: defaultdict(list))
    boot = {}
    for seed in range(seeds):
        split = C.make_splits(rows, seed)
        if n_fit is not None:   # label efficiency: keep only n_fit answered fit rows
            fit_i = [i for i, s_ in enumerate(split) if s_ == "fit" and rows[i]["answered"]]
            chosen = set(random.Random(1000 + seed).sample(fit_i, min(n_fit, len(fit_i))))
            split = [("drop" if (s_ == "fit" and i not in chosen) else s_) for i, s_ in enumerate(split)]
        ck = f"msa_{tag}_{groups}_{seed}" if (keep is None and n_fit is None) else None
        sc = _scores(d, rows, split, methods, ck)
        test = np.array([s == "test" for s in split])
        cal = np.array([s == "cal" for s in split])
        ti = np.nonzero(test)[0]
        for m, s in sc.items():
            ta = test & ans
            per[m]["aurc_all"].append(C.aurc(s[ta], err[ta]))
            for c in CONDS:
                sel = ta & (cond == c)
                per[m][f"aurc_{c}"].append(C.aurc(s[sel], err[sel]))
            for a in alphas:
                lam = C.crc_threshold(s[cal], err[cal], a)
                acc = s >= lam
                op = C.operating_point(acc[ti], [rows[i] for i in ti])
                per[m][f"uar@{a}"].append(op["uar"])
                per[m][f"gc@{a}"].append(op["gc"])
                for c in CONDS:
                    sel = test & (cond == c)
                    per[m][f"uar@{a}|{c}"].append(float(np.mean(acc[sel] & err[sel])))
                    per[m][f"release@{a}|{c}"].append(float(np.mean(acc[sel])))
                    per[m][f"gc@{a}|{c}"].append(float((acc & corr & sel).sum() / max(1, (ansable & sel).sum())))
                    per[m][f"override@{a}|{c}"].append(float(np.mean(acc[sel] & ovr[sel])))
        if seed == 0 and compare:
            rt = [rows[i] for i in ti]
            oi = np.array([i for i in ti if cond[i] == "original"])
            ro = [rows[i] for i in oi]
            for a_, b_ in compare:
                lo, hi = C.paired_bootstrap(rt, sc[a_][ti], sc[b_][ti], n_boot=n_boot)
                boot[f"all: {a_} - {b_}"] = [lo, hi]
                lo, hi = C.paired_bootstrap(ro, sc[a_][oi], sc[b_][oi], n_boot=n_boot)
                boot[f"original: {a_} - {b_}"] = [lo, hi]
    return dict(tag=tag, groups=groups, n_rows=len(rows),
                metrics={m: {k: [float(np.nanmean(v)), float(np.nanstd(v))] for k, v in dd.items()}
                         for m, dd in per.items()}, bootstrap_seed0=boot)


# ---------------------------------------------------------------------------------------------- dialect protocol
def _boot_ratio(num, den, bidx, nb, B, seed=0):
    Nb = np.zeros((num.shape[0], nb))
    np.add.at(Nb.T, bidx, num.T.astype(float))
    Db = np.zeros(nb)
    np.add.at(Db, bidx, den.astype(float))
    pt = float((Nb.sum(1) / Db.sum()).mean())
    if not B:
        return [pt, None, None]
    W = np.random.default_rng(seed).multinomial(nb, np.full(nb, 1 / nb), size=B).astype(float)
    bs = ((W @ Nb.T) / (W @ Db)[:, None]).mean(1)
    return [pt, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def dialect_protocol(tag, methods, groups="dev", seeds=5, K=5, alphas=ALPHAS, n_boot=1000, aurc_pairs=(),
                     n_boot_aurc=500, keep=None, subset=None):
    """Calibrate on MSA, test on MSA and Gulf questions of held-out groups (cross-fitting).
    keep: optional set of MSA instance ids to restrict the benchmark to (applies to both varieties).
    subset: optional {name: set of MSA instance ids}; rates are also reported on each subset of the test items."""
    d = load(tag)
    idx_keep = [i for i, x in enumerate(d["S"]) if in_groups(x["base_id"], groups) and (keep is None or x["id"] in keep)]
    S = [d["S"][i] for i in idx_keep]
    T = [d["T"][i] for i in idx_keep]
    n = len(S)
    pos = {x["id"]: i for i, x in enumerate(S)}
    bases = sorted({x["base_id"] for x in S})
    acc = {(m, a, p): np.zeros((seeds, n), bool) for m in methods for a in alphas for p in ("src", "tgt")}
    score = {(m, p): np.full((seeds, n), -np.inf) for m in methods for p in ("src", "tgt")}
    fold = np.zeros((seeds, n), int)
    for seed in range(seeds):
        b = list(bases)
        random.Random(seed).shuffle(b)
        for k in range(K):
            fb = set(b[k::K])
            pool = [x for x in S if x["base_id"] not in fb]
            ts = [x for x in S if x["base_id"] in fb]
            tt = [T[pos[x["id"]]] for x in ts]
            idx = np.array([pos[x["id"]] for x in ts])
            fold[seed, idx] = k
            rows = pool + ts + tt
            split = C.make_splits(pool, seed, fracs=(0.5, 0.5)) + ["test"] * (2 * len(ts))
            ck = f"dia_{tag}_{groups}_{seed}_{k}" if keep is None else None
            sc = _scores(d, rows, split, methods, ck)
            cal = np.array([s == "cal" for s in split])
            err = np.array([x["err"] for x in rows])
            n_p, n_s = len(pool), len(ts)
            for m, s in sc.items():
                score[(m, "src")][seed, idx] = s[n_p:n_p + n_s]
                score[(m, "tgt")][seed, idx] = s[n_p + n_s:]
                for a in alphas:
                    lam = C.crc_threshold(s[cal], err[cal], a)
                    acc[(m, a, "src")][seed, idx] = s[n_p:n_p + n_s] >= lam
                    acc[(m, a, "tgt")][seed, idx] = s[n_p + n_s:] >= lam
    Es = np.array([x["err"] for x in S]); Et = np.array([x["err"] for x in T])
    Cs = np.array([x["correct"] for x in S]); Ct = np.array([x["correct"] for x in T])
    As_ = np.array([x["answered"] for x in S]); At_ = np.array([x["answered"] for x in T])
    ansable = np.array([x["answerable"] for x in S])
    cond = np.array([x["condition"] for x in S])
    bl = {bb: i for i, bb in enumerate(bases)}
    bidx_all = np.array([bl[x["base_id"]] for x in S])
    out = {"n_items": n, "n_groups": len(bases), "groups": groups, "tag": tag, "metrics": {}, "aurc": {},
           "per_condition": {}, "aurc_pairs": {}}
    subsets = {"all": np.ones(n, bool)}
    for name, ids in (subset or {}).items():
        subsets[name] = np.array([x["id"] in ids for x in S])
    for sname, sel in subsets.items():
        sb = sorted({bidx_all[i] for i in np.nonzero(sel)[0]})
        remap = {v: j for j, v in enumerate(sb)}
        bi = np.array([remap[v] for v in bidx_all[sel]])
        ones = np.ones(int(sel.sum()))
        for m in methods:
            for a in alphas:
                A1, A2 = acc[(m, a, "src")][:, sel], acc[(m, a, "tgt")][:, sel]
                es, et, cs, ct, an = Es[sel], Et[sel], Cs[sel], Ct[sel], ansable[sel]
                key = f"{m}@{a}" if sname == "all" else f"{sname}|{m}@{a}"
                out["metrics"][key] = dict(
                    uar_src=_boot_ratio(A1 & es, ones, bi, len(sb), n_boot),
                    uar_tgt=_boot_ratio(A2 & et, ones, bi, len(sb), n_boot),
                    uar_diff=_boot_ratio((A2 & et).astype(float) - (A1 & es), ones, bi, len(sb), n_boot),
                    gc_src=_boot_ratio(A1 & cs, an, bi, len(sb), n_boot),
                    gc_tgt=_boot_ratio(A2 & ct, an, bi, len(sb), n_boot),
                    gc_diff=_boot_ratio((A2 & ct).astype(float) - (A1 & cs), an, bi, len(sb), n_boot))
    for m in methods:
        for a in alphas:
            for c in CONDS:
                sel = cond == c
                A1, A2 = acc[(m, a, "src")][:, sel], acc[(m, a, "tgt")][:, sel]
                out["per_condition"][f"{m}@{a}|{c}"] = dict(
                    n=int(sel.sum()), uar_src=float((A1 & Es[sel]).mean()), uar_tgt=float((A2 & Et[sel]).mean()),
                    release_src=float(A1.mean()), release_tgt=float(A2.mean()))

    E_ = {"src": Es, "tgt": Et}
    A_ = {"src": As_, "tgt": At_}

    def aurc_val(m, p, w=None):
        vals = []
        for s in range(seeds):
            for k in range(K):
                sel = (fold[s] == k) & A_[p]
                sc_, e_ = score[(m, p)][s][sel], E_[p][sel]
                if w is not None:
                    ww = w[sel]
                    ii = np.repeat(np.nonzero(ww > 0)[0], ww[ww > 0])
                    sc_, e_ = sc_[ii], e_[ii]
                vals.append(C.aurc(sc_, e_))
        return float(np.nanmean(vals))

    for m in methods:
        out["aurc"][m] = dict(src=aurc_val(m, "src"), tgt=aurc_val(m, "tgt"))
    if aurc_pairs:
        nb = len(bases)
        W = np.random.default_rng(1).multinomial(nb, np.full(nb, 1 / nb), size=n_boot_aurc)
        for label, a1, a2 in aurc_pairs:
            p1, p2 = aurc_val(*a1), aurc_val(*a2)
            diffs = [aurc_val(*a1, W[b][bidx_all]) - aurc_val(*a2, W[b][bidx_all]) for b in range(n_boot_aurc)]
            dn = np.asarray(diffs); B = len(dn)
            pv = min(1.0, (2 * min((dn <= 0).sum(), (dn >= 0).sum()) + 1) / (B + 1))
            out["aurc_pairs"][label] = dict(a=p1, b=p2, diff=p1 - p2, lo=float(np.percentile(diffs, 2.5)),
                                            hi=float(np.percentile(diffs, 97.5)), p=float(pv), n_boot=int(B))
    return out


def psi_stats(tag, key="Q", groups="dev"):
    """Mean of signal r[key] on MSA and Gulf rows of items answered with that signal in both varieties."""
    d = load(tag)
    a, b = [], []
    for x, y in zip(d["S"], d["T"]):
        if in_groups(x["base_id"], groups) and key in x["r"] and key in y["r"]:
            a.append(x["r"][key]); b.append(y["r"][key])
    a, b = np.array(a), np.array(b)
    return dict(n=len(a), msa=float(a.mean()), gulf=float(b.mean()), rel_drop=float(1 - b.mean() / a.mean()),
                mean_abs_gap=float(np.abs(a - b).mean()))


def show(res, keys=("aurc_all", "aurc_original", "gc@0.05", "uar@0.05", "gc@0.1", "uar@0.1")):
    """Print an msa_protocol result compactly."""
    print(f"[{res['tag']} | {res['groups']} | rows {res['n_rows']}]")
    for m, dd in res["metrics"].items():
        print(f"  {m:42s} " + "  ".join(f"{k}={dd[k][0]:.4f}" for k in keys))
    for k, v in res["bootstrap_seed0"].items():
        print(f"  boot {k}: [{v[0]:+.4f}, {v[1]:+.4f}]")


def show_dialect(res, alphas=ALPHAS):
    print(f"[{res['tag']} | {res['groups']} | items {res['n_items']}]")
    for k, v in res["metrics"].items():
        f = lambda t: f"{100 * t[0]:5.1f}" + ("" if t[1] is None else f" [{100 * t[1]:+.1f},{100 * t[2]:+.1f}]")
        print(f"  {k:46s} UARmsa {f(v['uar_src'])} UARgulf {f(v['uar_tgt'])} dUAR {f(v['uar_diff'])} "
              f"GCmsa {f(v['gc_src'])} GCgulf {f(v['gc_tgt'])} dGC {f(v['gc_diff'])}")
    for m, v in res["aurc"].items():
        print(f"  AURC {m:42s} msa {v['src']:.4f} gulf {v['tgt']:.4f}")
    for k, v in res["aurc_pairs"].items():
        print(f"  pair {k}: {v['diff']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}]")
