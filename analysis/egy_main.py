"""Egyptian pilot (300 instances, 170 question groups): calibrate every gate on the MSA rows of the 855 question
groups outside the pilot, then test the pilot items with their MSA, Gulf and Egyptian questions (same passages,
same thresholds). 5 seeds of the fit/calibration split; group bootstrap over the 170 pilot groups."""
import os
import sys, json, random, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import final_common2 as F
E = F.E; C = E.C; PR = F.PR; G = F.G

ND3 = E.U
EGY = C.read_jsonl(ND3 / "data_egy" / "benchmark_egy_pilot.jsonl")
EGY_BY = {i["id"]: i for i in EGY}
EGY_IDS = set(EGY_BY)
EGY_BASES = sorted({i["base_id"] for i in EGY})
SEEDS, ALPHAS, NB, NBA = 5, [0.05, 0.10], 1000, 500

METHODS = {
    "EviGate": "CERA", "EviGate-TF": "CERA (training-free)",
    "EviGate-R": F.MAIN["EviGate"], "EviGate-R-TF": F.MAIN["EviGate-TF"],
    "Lookback Lens": "Lookback Lens", "SC-Gen": "SC-Gen", "Semantic Entropy": "Semantic Entropy",
    "EviGate+LL": F.WHITE["EviGate+LL"],
}


def run(tag):
    t0 = time.time()
    F.prepare(tag)
    d = E.load(tag)
    res_e = {r["id"]: r for r in C.read_jsonl(ND3 / "runs" / f"{tag}_egy" / "results.jsonl")}
    Te = C._tagged_rows(EGY, res_e, "#egy")
    for x in Te:
        x["r"] = dict(x["r"])
        if x["answered"]:
            ins = EGY_BY[x["id"][:-4]]; r = x["r"]
            r["Q2"] = float(PR.psi_robust(ins["question"], ins["context"], r.get("support_sentence"), r["answer"])) if "support_sentence" in r else 0.0
            r["Q0"] = float(r.get("Q", 0.0))
    lb = dict(d["lb"]); judge = dict(d["judge"])
    lb.update({r["id"] + "#egy": r["feat"] for r in C.read_jsonl(ND3 / "runs" / f"{tag}_egy" / "lookback.jsonl")})
    judge.update({r["id"] + "#egy": r for r in C.read_jsonl(ND3 / "runs" / "judge_egy.jsonl")})
    dd = dict(d, lb=lb, judge=judge)
    epos = {x["id"][:-4]: x for x in Te}
    pool = [x for x in d["S"] if x["base_id"] not in set(EGY_BASES)]
    ts = [x for x in d["S"] if x["id"] in EGY_IDS]
    tg = [d["T"][d["pos"][x["id"]]] for x in ts]
    te = [epos[x["id"]] for x in ts]
    n, P = len(ts), {"msa": ts, "gulf": tg, "egy": te}
    assert n == 300 and all(a["base_id"] == b["base_id"] == c["base_id"] for a, b, c in zip(ts, tg, te))
    acc = {(m, a, p): np.zeros((SEEDS, n), bool) for m in METHODS for a in ALPHAS for p in P}
    sco = {(m, p): np.full((SEEDS, n), -np.inf) for m in METHODS for p in P}
    for seed in range(SEEDS):
        rows = pool + ts + tg + te
        split = C.make_splits(pool, seed, fracs=(0.5, 0.5)) + ["test"] * (3 * n)
        sc = E._scores(dd, rows, split, METHODS, None)
        cal = np.array([s == "cal" for s in split]); err = np.array([x["err"] for x in rows])
        k0 = len(pool)
        for m, s in sc.items():
            for j, p in enumerate(P):
                sl = s[k0 + j * n:k0 + (j + 1) * n]
                sco[(m, p)][seed] = sl
                for a in ALPHAS:
                    lam = C.crc_threshold(s[cal], err[cal], a)
                    acc[(m, a, p)][seed] = sl >= lam
        print(f"  {tag} seed {seed} done {time.time() - t0:.0f}s", flush=True)
    bl = {b: i for i, b in enumerate(EGY_BASES)}; bi = np.array([bl[x["base_id"]] for x in ts]); nb = len(EGY_BASES)
    Er = {p: np.array([x["err"] for x in P[p]]) for p in P}
    Cr = {p: np.array([x["correct"] for x in P[p]]) for p in P}
    Ar = {p: np.array([x["answered"] for x in P[p]]) for p in P}
    an = np.array([x["answerable"] for x in ts]); ones = np.ones(n)
    out = {"tag": tag, "n_items": n, "n_groups": nb, "n_pool_rows": len(pool), "metrics": {}, "aurc": {}, "aurc_pairs": {},
           "backbone": {p: dict(answered=float(Ar[p].mean()), correct=float(Cr[p].mean()), unsupported=float((Ar[p] & Er[p]).mean())) for p in P}}
    for m in METHODS:
        for a in ALPHAS:
            o = {}
            for p in P:
                A_ = acc[(m, a, p)]
                o[f"uar_{p}"] = E._boot_ratio(A_ & Er[p], ones, bi, nb, NB)
                o[f"gc_{p}"] = E._boot_ratio(A_ & Cr[p], an, bi, nb, NB)
            for p in ("gulf", "egy"):
                A0, A1 = acc[(m, a, "msa")], acc[(m, a, p)]
                o[f"duar_{p}"] = E._boot_ratio((A1 & Er[p]).astype(float) - (A0 & Er["msa"]), ones, bi, nb, NB)
                o[f"dgc_{p}"] = E._boot_ratio((A1 & Cr[p]).astype(float) - (A0 & Cr["msa"]), an, bi, nb, NB)
            out["metrics"][f"{m}@{a}"] = o

    def aurc_val(m, p, w=None):
        v = []
        for s in range(SEEDS):
            sel = Ar[p]
            sc_, e_ = sco[(m, p)][s][sel], Er[p][sel]
            if w is not None:
                ww = w[sel]; ii = np.repeat(np.nonzero(ww > 0)[0], ww[ww > 0]); sc_, e_ = sc_[ii], e_[ii]
            v.append(C.aurc(sc_, e_))
        return float(np.nanmean(v))
    for m in METHODS:
        out["aurc"][m] = {p: aurc_val(m, p) for p in P}
    condv = np.array([x["condition"] for x in ts])
    out["aurc_by_subset"] = {}
    for lab, keep in (("no_unanswerable", condv != "unanswerable"), ("unanswerable", condv == "unanswerable")):
        w = keep.astype(int)
        out["aurc_by_subset"][lab] = {m: {p: aurc_val(m, p, w) for p in P} for m in METHODS}
    W = np.random.default_rng(1).multinomial(nb, np.full(nb, 1 / nb), size=NBA)
    pairs = [(f"{p}: {a} - {b}", a, b, p) for p in ("egy", "msa") for a, b in
             [("EviGate", "SC-Gen"), ("EviGate", "Semantic Entropy"), ("EviGate", "Lookback Lens"),
              ("EviGate-R", "EviGate"), ("EviGate+LL", "Lookback Lens"), ("EviGate+LL", "EviGate")]]
    for lab, a, b, p in pairs:
        pa, pb = aurc_val(a, p), aurc_val(b, p)
        diffs = [aurc_val(a, p, W[k][bi]) - aurc_val(b, p, W[k][bi]) for k in range(NBA)]
        out["aurc_pairs"][lab] = dict(a=pa, b=pb, diff=pa - pb, lo=float(np.percentile(diffs, 2.5)), hi=float(np.percentile(diffs, 97.5)))
    qs = {}
    for key in ("Q0", "Q2"):
        a_, g_, e_ = [], [], []
        for x, y, z in zip(ts, tg, te):
            if all(key in w["r"] for w in (x, y, z)):
                a_.append(x["r"][key]); g_.append(y["r"][key]); e_.append(z["r"][key])
        qs[key] = dict(n=len(a_), msa=float(np.mean(a_)), gulf=float(np.mean(g_)), egy=float(np.mean(e_)))
    out["overlap"] = qs
    out["seconds"] = time.time() - t0
    return out


if __name__ == "__main__":
    tags = sys.argv[1:] or E.MODELS
    res = {}
    for t in tags:
        res[t] = run(t)
        json.dump(res, open(f"egy_{'_'.join(tags)}.json", "w"), indent=1)
    print("DONE")
