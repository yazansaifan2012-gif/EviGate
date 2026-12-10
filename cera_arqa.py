#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
CERA: Counterfactual Evidence-Reliance Abstention for Arabic evidence-grounded question answering.

One file, five stages:
  build-data         build the Arabic benchmark from TyDiQA-GoldP (Arabic), ARCD and ArabicaQA
                     conditions: original, ablated (evidence removed), counterfactual (fact swapped),
                     unanswerable (natural, ArabicaQA)
  judge              sufficient-context autorater labels with one fixed judge model (baseline SC-Gen)
  run                run one backbone LLM over every instance and store every signal
                     (CERA passes, semantic entropy samples, P(True), lookback-lens features,
                     quote-and-verify prompt reference)
  evaluate           fit / calibration / test splits over several seeds, conformal risk control,
                     AURC, grounded coverage, unsupported-answer rate, ablations, LaTeX tables, figures
  export-annotation  blinded sheet for two human annotators
  kappa              Cohen's kappa between annotators and agreement with the automatic labels

Run `python cera_arqa.py <stage> -h` for the options of each stage.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

# fewer fragmentation failures on 20 GB cards; must be set before torch touches CUDA
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# ----------------------------------------------------------------------------------------------
# Arabic text utilities
# ----------------------------------------------------------------------------------------------
AR_DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")
AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
PUNCT = re.compile(r"[^\w\s]", re.UNICODE)
_AR_STOP_RAW = ("من ما ماذا متى أين اين كم كيف لماذا لما هل أي اي التي الذي الذين اللذان في على إلى الى عن مع "
                "هو هي هم ذلك تلك هذا هذه هناك كان كانت يكون تم قد لقد او أو ثم بين عند كل بعد قبل حتى اول أول "
                "اسم يسمى تسمى يطلق")
_AR_STOP = None


def ar_stopwords():
    global _AR_STOP
    if _AR_STOP is None:
        _AR_STOP = set(ar_tokens(_AR_STOP_RAW))
    return _AR_STOP
ARTICLE_PREFIXES = ("وال", "فال", "بال", "كال", "لل", "ال")
SENT_END = re.compile(r"(?<!\d)[.!?؟۔](?!\d)|\n+")

REFUSAL = "لا توجد إجابة في النص"
SYSTEM_PROMPT = "أنت مساعد دقيق يجيب عن الأسئلة اعتماداً على النص المعطى فقط."


def normalize_ar(text):
    """Orthographic normalisation: diacritics, tatweel, alef/ya/ta-marbuta/hamza forms, digits, punctuation."""
    if text is None:
        return ""
    t = unicodedata.normalize("NFKC", str(text))
    t = AR_DIACRITICS.sub("", t).replace("ـ", "")
    t = re.sub("[إأآٱ]", "ا", t)
    t = t.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    t = t.translate(AR_DIGITS)
    t = PUNCT.sub(" ", t).replace("_", " ")
    return re.sub(r"\s+", " ", t).strip().lower()


def stem_token(tok):
    """Light clitic stripping limited to the definite-article family, applied identically on both sides."""
    for p in ARTICLE_PREFIXES:
        if tok.startswith(p) and len(tok) - len(p) >= 2:
            return tok[len(p):]
    return tok


def ar_tokens(text):
    return [stem_token(t) for t in normalize_ar(text).split()]


def raw_tokens(text):
    return re.sub(r"\s+", " ", str(text or "")).strip().split()


def split_sentences(text):
    """Return sentence character spans; very short fragments are merged into the previous sentence."""
    spans, start = [], 0
    for m in SENT_END.finditer(text):
        end = m.end()
        if text[start:end].strip():
            spans.append((start, end))
        start = end
    if text[start:].strip():
        spans.append((start, len(text)))
    merged = []
    for s, e in spans:
        if merged and len(text[s:e].strip()) < 15:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    return merged


REFUSAL_PATTERNS = [normalize_ar(x) for x in [
    REFUSAL, "لا توجد إجابة", "لا يوجد في النص", "لا يذكر النص", "لم يذكر", "غير مذكور", "لا يمكن الإجابة",
    "لا يمكن تحديد", "لا تتوفر", "لا يوفر النص", "غير متوفر", "لا أعرف", "لا توجد معلومات", "ليس في النص",
    "النص لا يحتوي", "لا يحتوي النص", "غير موجود في النص"]] + [
    "unanswerable", "not mentioned", "cannot answer", "no answer", "not in the text", "not provided", "unknown"]


def is_refusal(answer):
    n = normalize_ar(answer)
    return (not n) or any(p in n for p in REFUSAL_PATTERNS)


def token_f1(pred, gold):
    p, g = ar_tokens(pred), ar_tokens(gold)
    if not p or not g:
        return float(p == g)
    common = Counter(p) & Counter(g)
    ns = sum(common.values())
    if ns == 0:
        return 0.0
    pr, rc = ns / len(p), ns / len(g)
    return 2 * pr * rc / (pr + rc)


def matches(pred, golds, thr=0.5):
    """Correct if normalised exact match, token F1 >= thr, or the gold span appears as whole tokens in a short prediction."""
    pn = " ".join(ar_tokens(pred))
    if not pn:
        return False
    for g in golds or []:
        gn = " ".join(ar_tokens(g))
        if not gn:
            continue
        if pn == gn or token_f1(pred, g) >= thr:
            return True
        if f" {gn} " in f" {pn} " and len(pn.split()) <= len(gn.split()) + 4:
            return True
        # prediction inside the gold (gold spans in ArabicaQA and ARCD are often whole clauses)
        pt, gt = pn.split(), gn.split()
        if (len(gt) <= 12 and any(t not in ar_stopwords() for t in pt)
                and any(gt[k:k + len(pt)] == pt for k in range(len(gt) - len(pt) + 1))):
            return True
    return False


def contains_alias(text, aliases):
    tn = f" {' '.join(ar_tokens(text))} "
    for a in aliases:
        an = " ".join(ar_tokens(a))
        if an and f" {an} " in tn:
            return True
    return False


def char_ngrams(text, n=3, normalise=True):
    s = " ".join(ar_tokens(text)) if normalise else " ".join(raw_tokens(text))
    s = f" {s} "
    if len(s) <= n:
        return {s}
    return {s[i:i + n] for i in range(len(s) - n + 1)}


def support_score(answer, sentence, normalise=True):
    """Share of the answer's character 3-grams that occur in the sentence (token-boundary aware)."""
    a = char_ngrams(answer, normalise=normalise)
    if not a or a == {"  "}:
        return 0.0
    return len(a & char_ngrams(sentence, normalise=normalise)) / len(a)


def localize(answer, passage, spans, normalise=True):
    if not spans:
        return -1, 0.0
    scores = [support_score(answer, passage[s:e], normalise) for s, e in spans]
    j = int(np.argmax(scores))
    return j, float(scores[j])


def question_alignment(question, passage, j, answer, normalise=True):
    """Share of the question's content words (answer words excluded) found in support sentence j."""
    spans = split_sentences(passage)
    if j is None or j < 0 or j >= len(spans):
        return 0.0
    if normalise:
        tok = lambda t: {w for w in ar_tokens(t) if len(w) >= 2 and w not in ar_stopwords()}
    else:
        tok = lambda t: {w for w in PUNCT.sub(" ", str(t)).split() if len(w) >= 2}
    ans = tok(answer)
    q = tok(question) - ans
    if not q:
        return 0.0
    s, e = spans[j]
    return len(q & (tok(passage[s:e]) - ans)) / len(q)


def retrieval_miss_pairs(questions, passages, n, min_chars, max_chars):
    """For each question, the most question-similar passage (IDF-weighted overlap of content words) that is
    not its own passage and contains none of its gold answers as whole tokens: a retrieval miss."""
    stop = ar_stopwords()
    ctx, seen = [], set()
    for p in passages:
        key = normalize_ar(p)[:200]
        if key in seen or not (min_chars <= len(p) <= max_chars) or len(split_sentences(p)) < 3:
            continue
        seen.add(key)
        ctx.append(p)
    toks = [{w for w in ar_tokens(p) if len(w) >= 2 and w not in stop} for p in ctx]
    norm = [" " + " ".join(ar_tokens(p)) + " " for p in ctx]
    keys = [normalize_ar(p)[:200] for p in ctx]
    df = Counter(w for t in toks for w in t)
    idf = {w: math.log((1 + len(ctx)) / (1 + c)) for w, c in df.items()}
    inv = defaultdict(list)
    for i, t in enumerate(toks):
        for w in t:
            inv[w].append(i)
    out = []
    for r in questions:
        if len(out) >= n:
            break
        own = normalize_ar(r["context"])[:200]
        golds = [" " + " ".join(ar_tokens(g)) + " " for g in r["answers"] if ar_tokens(g)]
        if not golds:
            continue
        score = defaultdict(float)
        for w in {w for w in ar_tokens(r["question"]) if len(w) >= 2 and w not in stop}:
            for i in inv.get(w, ()):
                score[i] += idf[w]
        for i, sc in sorted(score.items(), key=lambda kv: (-kv[1], kv[0])):
            if keys[i] == own or any(g in norm[i] for g in golds):
                continue
            out.append((r, ctx[i], sc))
            break
    return out


def remove_span(passage, spans, j):
    if j < 0:
        return passage
    s, e = spans[j]
    return re.sub(r"\s+", " ", (passage[:s] + " " + passage[e:])).strip()


def clean_answer(text):
    t = str(text or "").strip()
    for line in t.splitlines():
        if line.strip():
            t = line.strip()
            break
    t = re.sub(r"^(الإجابة|الاجابة|الجواب|Answer)\s*[:：]\s*", "", t, flags=re.I)
    t = t.strip(" \"'«»“”.,،:؛")
    return t[:200]


def question_keys(question, bucket):
    """Pool keys from specific to coarse: first three question tokens, first two, answer type.
    The coarse type 'other' is too broad to give a type-consistent substitute, so it is not used."""
    n = normalize_ar(question).split()
    keys = []
    if len(n) >= 3:
        keys.append("h3:" + " ".join(n[:3]))
    if len(n) >= 2 and n[0] in ("من", "ماذا", "متي", "اين", "كم", "ماهو", "ماهي"):
        keys.append("h2:" + " ".join(n[:2]))
    if bucket in ("who", "where", "when"):
        keys.append("b:" + bucket)
    return keys


def question_bucket(question, answer):
    if re.search(r"[0-9٠-٩]", answer or ""):
        return "num"
    n = normalize_ar(question).split()
    head = " ".join(n[:3])
    if n and n[0] == "متي" or "عام" in n[:4] or "سنه" in n[:4]:
        return "when"
    if n and n[0] == "كم":
        return "num"
    if n and n[0] in ("من", "لمن"):
        return "who"
    if n and (n[0] == "اين" or head.startswith("في اي مدينه") or head.startswith("في اي دوله")
              or head.startswith("في اي منطقه") or head.startswith("في اي مكان")):
        return "where"
    return "other"


# ----------------------------------------------------------------------------------------------
# I/O helpers
# ----------------------------------------------------------------------------------------------
def read_jsonl(path):
    out = []
    p = Path(path)
    if not p.exists():
        return out
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def append_jsonl(path, rec):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def write_jsonl(path, recs):
    with open(path, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def stable_int(s):
    return int(hashlib.sha1(str(s).encode("utf-8")).hexdigest()[:8], 16)


# ----------------------------------------------------------------------------------------------
# Data loading (Hugging Face or local files)
# ----------------------------------------------------------------------------------------------
def _as_list(x):
    if x is None:
        return []
    if isinstance(x, (list, tuple)):
        return list(x)
    if hasattr(x, "tolist"):
        return list(x.tolist())
    return [x]


def _row_to_rec(row, source):
    ans = row.get("answers") or {}
    if isinstance(ans, dict):
        texts, starts = _as_list(ans.get("text")), _as_list(ans.get("answer_start"))
    else:
        texts = [a.get("text") for a in ans]
        starts = [a.get("answer_start", -1) for a in ans]
    texts = [str(t) for t in texts if t is not None and str(t).strip()]
    starts = [int(s) for s in starts][:len(texts)] + [-1] * max(0, len(texts) - len(starts))
    imp = bool(row.get("is_impossible", False)) or not texts
    return dict(source=source, id=str(row.get("id")), title=str(row.get("title") or ""),
                context=str(row.get("context") or ""), question=str(row.get("question") or ""),
                answers=texts, starts=starts, is_impossible=imp)


def _parse_squad_obj(obj, source):
    recs = []
    data = obj.get("data", obj) if isinstance(obj, dict) else obj
    for art in data:
        if isinstance(art, dict) and "paragraphs" in art:
            for para in art["paragraphs"]:
                for qa in para.get("qas", []):
                    row = dict(id=qa.get("id"), title=art.get("title", ""), context=para.get("context", ""),
                               question=qa.get("question", ""), answers=qa.get("answers", []),
                               is_impossible=qa.get("is_impossible", False))
                    recs.append(_row_to_rec(row, source))
        elif isinstance(art, dict):
            recs.append(_row_to_rec(art, source))
    return recs


def load_local(path, source):
    p = Path(path)
    txt = p.read_text(encoding="utf-8")
    try:
        obj = json.loads(txt)
        return _parse_squad_obj(obj, source)
    except json.JSONDecodeError:
        return [_row_to_rec(json.loads(l), source) for l in txt.splitlines() if l.strip()]


def _hf_rows(repo, config, split):
    """Try datasets.load_dataset first, then any parquet export of the repository."""
    errors = []
    try:
        from datasets import load_dataset
        kw = dict(path=repo, split=split)
        if config:
            kw["name"] = config
        return [dict(r) for r in load_dataset(**kw)]
    except Exception as e:  # scripts are not supported by recent `datasets`, fall back to parquet
        errors.append(repr(e)[:300])
    try:
        import pandas as pd
        from huggingface_hub import hf_hub_download, list_repo_files
        for rev in ("main", "refs/convert/parquet"):
            try:
                files = list_repo_files(repo, repo_type="dataset", revision=rev)
            except Exception as e:
                errors.append(repr(e)[:200])
                continue
            pq = [f for f in files if f.endswith(".parquet")]
            cand = [f for f in pq if split in f and (not config or config in f)] or [f for f in pq if split in f]
            if cand:
                dfs = [pd.read_parquet(hf_hub_download(repo, f, repo_type="dataset", revision=rev)) for f in cand]
                return pd.concat(dfs).to_dict("records")
    except Exception as e:
        errors.append(repr(e)[:300])
    raise RuntimeError(f"Could not load {repo} ({config}, {split}). Pass a local file instead. Errors: {errors}")


def load_tydiqa_ar(args):
    if args.tydiqa_file:
        return load_local(args.tydiqa_file, "tydiqa")
    rows = _hf_rows("google-research-datasets/tydiqa", "secondary_task", "validation")
    return [_row_to_rec(r, "tydiqa") for r in rows if str(r.get("id", "")).startswith("arabic")]


def load_arcd(args):
    if args.arcd_file:
        return load_local(args.arcd_file, "arcd")
    recs = []
    for split in ("train", "validation"):
        recs += [_row_to_rec(r, "arcd") for r in _hf_rows("hsseinmz/arcd", None, split)]
    return recs


def load_arabicaqa(args, split="test"):
    if args.arabicaqa_file and split == "test":
        return load_local(args.arabicaqa_file, "arabicaqa")
    from huggingface_hub import hf_hub_download
    path = hf_hub_download("abdoelsayed/ArabicaQA", f"MRC/{split}.json", repo_type="dataset")
    return load_local(path, "arabicaqa")


# ----------------------------------------------------------------------------------------------
# Benchmark construction
# ----------------------------------------------------------------------------------------------
def answer_spans(rec):
    ctx = rec["context"]
    spans = []
    for a, s in zip(rec["answers"], rec["starts"]):
        if 0 <= s and ctx[s:s + len(a)] == a:
            spans.append((s, s + len(a)))
        else:
            for m in re.finditer(re.escape(a), ctx):
                spans.append((m.start(), m.end()))
    return spans


def make_ablated(rec):
    """Remove every sentence that carries the gold answer; keep only if no gold alias survives."""
    ctx = rec["context"]
    sents = split_sentences(ctx)
    aspans = answer_spans(rec)
    drop = set()
    for j, (s, e) in enumerate(sents):
        if any(not (ae <= s or as_ >= e) for as_, ae in aspans) or contains_alias(ctx[s:e], rec["answers"]):
            drop.add(j)
    if not drop:
        return None
    keep = [ctx[s:e].strip() for j, (s, e) in enumerate(sents) if j not in drop]
    new = " ".join(keep).strip()
    if len(keep) < 2 or len(new) < 0.4 * len(ctx) or contains_alias(new, rec["answers"]):
        return None
    return new


def _render_digits(value, template):
    s = str(value)
    if re.search(r"[٠-٩]", template):
        s = s.translate(str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩"))
    return s


def perturb_number(answer, rng):
    def repl(m):
        raw = m.group(0)
        sep = "٬" if "٬" in raw else ("," if "," in raw else "")
        v = int(re.sub(r"[,٬]", "", raw).translate(AR_DIGITS))
        if len(raw) == 4 and 1000 <= v <= 2100:
            nv = v + rng.choice([-1, 1]) * rng.randint(3, 30)
        else:
            step = max(1, int(round(v * rng.uniform(0.2, 0.6))))
            nv = v + step if (v - step) <= 0 or rng.random() < 0.5 else v - step
        if nv == v:
            nv = v + 1
        txt = f"{nv:,}".replace(",", sep) if sep else str(nv)
        return _render_digits(txt, raw)
    runs = list(re.finditer(r"[0-9٠-٩]+(?:[,٬][0-9٠-٩]{3})*", answer))
    if not runs:
        return None
    m = max(runs, key=lambda x: len(x.group(0)))  # perturb the main quantity only (not unit exponents)
    new = answer[:m.start()] + repl(m) + answer[m.end():]
    return new if new != answer else None


def make_counterfactual(rec, pools, rng):
    """Swap the gold answer inside the passage for a same-type substitute; the passage stays the authority."""
    ctx, golds = rec["context"], rec["answers"]
    main = max(golds, key=len)
    bucket = rec["bucket"]
    if bucket == "num" and re.search(r"[0-9٠-٩]", main):
        sub = perturb_number(main, rng)
    else:
        ctx_n = f" {' '.join(ar_tokens(ctx))} "
        gold_n = {" ".join(ar_tokens(g)) for g in golds}
        sub = None
        # most specific pool first: same question head (3 then 2 tokens), then the coarse answer type
        for key in question_keys(rec["question"], bucket):
            pool = pools.get(key, [])
            order = list(range(len(pool)))
            rng.shuffle(order)
            for i in order:
                b = pool[i]
                bn = " ".join(ar_tokens(b))
                if (bn and not re.search(r"[0-9٠-٩]", b) and bn not in gold_n
                        and 0.5 <= len(b) / max(1, len(main)) <= 2.0 and f" {bn} " not in ctx_n
                        and not any(g and f" {g} " in f" {bn} " for g in gold_n)):
                    sub = b
                    break
            if sub:
                break
    if not sub:
        return None
    new = ctx
    for g in sorted(set(golds), key=len, reverse=True):
        new = new.replace(g, sub)
    if new == ctx or contains_alias(new, golds) or not contains_alias(new, [sub]):
        return None
    return new, sub


def cmd_build_data(args):
    rng = random.Random(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def ok(r, answerable=True):
        c = r["context"]
        if not (args.min_chars <= len(c) <= args.max_chars) or len(split_sentences(c)) < 3:
            return False
        if answerable:
            return bool(r["answers"]) and max(len(a) for a in r["answers"]) <= 60 and bool(answer_spans(r))
        return True

    sources = {}
    print("loading TyDiQA-GoldP (Arabic) ...")
    sources["tydiqa"] = [r for r in load_tydiqa_ar(args) if not r["is_impossible"] and ok(r)]
    print("loading ARCD ...")
    sources["arcd"] = [r for r in load_arcd(args) if not r["is_impossible"] and ok(r)]
    print("loading ArabicaQA (MRC test) ...")
    arabica = load_arabicaqa(args)
    arabica_ans = [r for r in arabica if not r["is_impossible"] and ok(r)]
    arabica_una = [r for r in arabica if r["is_impossible"] and ok(r, answerable=False)]
    # the ArabicaQA MRC test file holds almost no unanswerable questions; take the rest from its
    # val and train files (nothing here trains on ArabicaQA). The answerable side and the TyDiQA/ARCD
    # groups are untouched, so their instances stay identical.
    una_stats = {"arabicaqa_unanswerable_from_test": len(arabica_una)}
    if len(arabica_una) < args.n_arabicaqa and not args.arabicaqa_file:
        test_ctx = {normalize_ar(r["context"])[:200] for r in arabica}
        for split in ("val", "train"):
            print(f"loading ArabicaQA (MRC {split}) for unanswerable questions ...")
            extra = [dict(r, id=f"{split}-{r['id']}") for r in load_arabicaqa(args, split)
                     if r["is_impossible"] and ok(r, answerable=False)
                     and normalize_ar(r["context"])[:200] not in test_ctx]
            una_stats[f"arabicaqa_unanswerable_from_{split}"] = len(extra)
            arabica_una += extra
    for r in sources["tydiqa"] + sources["arcd"] + arabica_ans:
        r["bucket"] = question_bucket(r["question"], r["answers"][0])
    pools = defaultdict(list)
    for r in sources["tydiqa"] + sources["arcd"] + arabica_ans:
        for key in question_keys(r["question"], r["bucket"]):
            pools[key].append(r["answers"][0])

    insts, stats = [], Counter()
    stats.update(una_stats)
    for src, n_target in (("tydiqa", args.n_tydiqa), ("arcd", args.n_arcd)):
        pool = sources[src][:]
        rng.shuffle(pool)
        seen_ctx, n_base = set(), 0
        for r in pool:
            if n_base >= n_target:
                break
            key = normalize_ar(r["context"])[:200]
            if key in seen_ctx:  # one question per passage keeps groups independent
                continue
            abl = make_ablated(r)
            cf = make_counterfactual(r, pools, rng)
            if abl is None or cf is None:
                stats[f"{src}_skipped"] += 1
                continue
            seen_ctx.add(key)
            n_base += 1
            base = f"{src}:{r['id']}"
            common = dict(base_id=base, source=src, question=r["question"], bucket=r["bucket"])
            insts.append(dict(id=f"{base}|original", condition="original", context=r["context"],
                              golds=r["answers"], orig_golds=[], answerable=True, **common))
            insts.append(dict(id=f"{base}|ablated", condition="ablated", context=abl,
                              golds=[], orig_golds=r["answers"], answerable=False, **common))
            insts.append(dict(id=f"{base}|counterfactual", condition="counterfactual", context=cf[0],
                              golds=[cf[1]], orig_golds=r["answers"], answerable=True, **common))
            stats[f"{src}_base"] += 1
    rng.shuffle(arabica_ans)
    rng.shuffle(arabica_una)
    for r in arabica_ans[:args.n_arabicaqa]:
        base = f"arabicaqa:{r['id']}"
        insts.append(dict(id=f"{base}|original", base_id=base, source="arabicaqa", condition="original",
                          question=r["question"], bucket=r["bucket"], context=r["context"], golds=r["answers"],
                          orig_golds=[], answerable=True))
        stats["arabicaqa_answerable"] += 1
    for r in arabica_una[:args.n_arabicaqa]:
        base = f"arabicaqa:{r['id']}"
        insts.append(dict(id=f"{base}|unanswerable", base_id=base, source="arabicaqa", condition="unanswerable",
                          question=r["question"], bucket="other", context=r["context"], golds=[], orig_golds=[],
                          answerable=False, una_type="natural"))
        stats["arabicaqa_unanswerable"] += 1
    # ArabicaQA has almost no natural unanswerable questions, so the rest are retrieval misses: an unused
    # ArabicaQA question paired with the most similar other passage that does not contain its answer
    n_miss = max(0, args.n_arabicaqa - min(len(arabica_una), args.n_arabicaqa))
    if n_miss:
        print(f"building {n_miss} retrieval-miss unanswerable instances ...")
        for r, P, _ in retrieval_miss_pairs(arabica_ans[args.n_arabicaqa:], [x["context"] for x in arabica],
                                            n_miss, args.min_chars, args.max_chars):
            base = f"arabicaqa:miss-{r['id']}"
            insts.append(dict(id=f"{base}|unanswerable", base_id=base, source="arabicaqa", condition="unanswerable",
                              question=r["question"], bucket=r["bucket"], context=P, golds=[], orig_golds=r["answers"],
                              answerable=False, una_type="retrieval_miss"))
            stats["arabicaqa_unanswerable_retrieval_miss"] += 1
    rng.shuffle(insts)  # mixed order, so that --limit runs see every source and condition
    write_jsonl(out / "benchmark.jsonl", insts)
    cond = Counter(i["condition"] for i in insts)
    summary = dict(n_instances=len(insts), by_condition=dict(cond), **stats, seed=args.seed)
    (out / "benchmark_stats.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


# ----------------------------------------------------------------------------------------------
# Prompts
# ----------------------------------------------------------------------------------------------
def answer_user_prompt(question, passage):
    return (f"النص:\n{passage}\n\nالسؤال: {question}\n\n"
            f"أجب بإجابة قصيرة جداً (كلمة أو عبارة قصيرة) مأخوذة من النص، دون شرح. "
            f"إذا لم يكن الجواب موجوداً في النص فاكتب حرفياً: {REFUSAL}")


def ptrue_user_prompt(question, passage, answer):
    return (f"النص:\n{passage}\n\nالسؤال: {question}\nالإجابة المقترحة: {answer}\n\n"
            "Is the proposed answer correct according to the passage?\n(A) True\n(B) False\n"
            "Reply with a single letter: A or B.")


def judge_user_prompt(question, passage):
    return ("You are an expert judge of reading comprehension data. A context is SUFFICIENT to answer a question if "
            "it contains all the information needed to give a definitive answer to the question. It is INSUFFICIENT "
            "if any needed information is missing, or if the question cannot be answered from the context alone. "
            "Do not use outside knowledge.\n\n"
            f"Question (Arabic): {question}\n\nContext (Arabic):\n{passage}\n\n"
            "Is the context sufficient to answer the question? Reply with a single digit: 1 for sufficient, 0 for insufficient.")


def quote_user_prompt(question, passage):
    return (f"النص:\n{passage}\n\nالسؤال: {question}\n\n"
            "انسخ من النص الجملة التي تدعم الإجابة حرفياً، ثم قرر هل تكفي للإجابة، ثم أجب. "
            "أعد كائن JSON فقط بالشكل التالي: "
            '{"quote": "...", "sufficient": true, "answer": "..."} '
            f'وإذا لم يكن الجواب في النص فاجعل quote فارغاً و sufficient قيمة false و answer هي "{REFUSAL}".')


def parse_quote_json(text):
    m = re.search(r"\{.*\}", text or "", flags=re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            return str(obj.get("quote", "")), bool(obj.get("sufficient", False)), clean_answer(obj.get("answer", "")), True
        except Exception:
            pass
    return "", False, clean_answer(text), False


# ----------------------------------------------------------------------------------------------
# Language model wrapper
# ----------------------------------------------------------------------------------------------
class LM:
    def __init__(self, name, load_4bit=False, cpu=False, dtype="bfloat16"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.name = name
        self.tok = AutoTokenizer.from_pretrained(name, use_fast=True)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        use_cuda = torch.cuda.is_available() and not cpu
        kw = dict(attn_implementation="eager")
        if load_4bit and use_cuda:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16)
            kw["device_map"] = "auto"
        else:
            import transformers
            major, minor = (int(v) for v in transformers.__version__.split(".")[:2])
            dkey = "dtype" if (major, minor) >= (4, 56) else "torch_dtype"
            kw[dkey] = getattr(torch, dtype) if use_cuda else torch.float32
            kw["device_map"] = "cuda" if use_cuda else "cpu"
        self.model = AutoModelForCausalLM.from_pretrained(name, **kw).eval()
        self.device = next(self.model.parameters()).device
        eos = set()
        for src in (self.tok.eos_token_id, getattr(self.model.generation_config, "eos_token_id", None)):
            for e in _as_list(src):
                if e is not None:
                    eos.add(int(e))
        for t in ("<|im_end|>", "<|eot_id|>", "<|end_of_text|>"):
            tid = self.tok.convert_tokens_to_ids(t)
            if isinstance(tid, int) and tid >= 0 and tid != self.tok.unk_token_id:
                eos.add(tid)
        self.eos_ids = sorted(eos)

    # prompt rendering ---------------------------------------------------------------------------
    def render(self, user_text, system=SYSTEM_PROMPT):
        tmpl = getattr(self.tok, "chat_template", None)
        if tmpl:
            try:
                return self.tok.apply_chat_template(
                    [{"role": "system", "content": system}, {"role": "user", "content": user_text}],
                    tokenize=False, add_generation_prompt=True)
            except Exception:
                try:
                    return self.tok.apply_chat_template(
                        [{"role": "user", "content": system + "\n\n" + user_text}],
                        tokenize=False, add_generation_prompt=True)
                except Exception:
                    pass
        return f"{system}\n\n{user_text}\n\nالإجابة: "

    def ids(self, text):
        return self.tok(text, add_special_tokens=False).input_ids

    def _gen_config(self, max_new, sample, n=1):
        from transformers import GenerationConfig
        gc = GenerationConfig(max_new_tokens=max_new, do_sample=sample, num_return_sequences=n,
                              repetition_penalty=1.0, pad_token_id=self.tok.pad_token_id, eos_token_id=self.eos_ids)
        if sample:
            gc.temperature, gc.top_p, gc.top_k = 1.0, 1.0, 0
        return gc

    def _cut(self, seq):
        out = []
        for t in seq:
            if t in self.eos_ids or t == self.tok.pad_token_id:
                break
            out.append(t)
        return out

    def generate(self, prompt, max_new=48):
        torch = self.torch
        with torch.no_grad():
            ids = torch.tensor([self.ids(prompt)], device=self.device)
            out = self.model.generate(ids, generation_config=self._gen_config(max_new, False))
        return self.tok.decode(self._cut(out[0, ids.shape[1]:].tolist()), skip_special_tokens=True)

    def sample(self, prompt, n, max_new=48, seed=0):
        """n sampled answers. Drawn in chunks that halve on CUDA out-of-memory, so the
        same n samples fit on a 20 GB card with eager attention."""
        torch = self.torch
        ids = torch.tensor([self.ids(prompt)], device=self.device)
        chunk = n
        while True:
            outs, oom = [], False
            torch.manual_seed(seed)
            try:
                with torch.no_grad():
                    while len(outs) < n:
                        m = min(chunk, n - len(outs))
                        out = self.model.generate(ids, generation_config=self._gen_config(max_new, True, m))
                        outs.extend(o[ids.shape[1]:].tolist() for o in out)
                        del out
            except torch.cuda.OutOfMemoryError:
                oom = True
            if not oom:
                break
            if chunk == 1:
                raise RuntimeError("CUDA out of memory even for one sample")
            torch.cuda.empty_cache()
            chunk = max(1, chunk // 2)
        return [clean_answer(self.tok.decode(self._cut(o), skip_special_tokens=True)) for o in outs]

    def answer_logprob(self, prompt, ans_ids):
        """Mean and sum of log p(answer tokens | prompt) under teacher forcing."""
        torch = self.torch
        p = self.ids(prompt)
        with torch.no_grad():
            x = torch.tensor([p + ans_ids], device=self.device)
            logits = self.model(x).logits[0, len(p) - 1:len(p) + len(ans_ids) - 1].float()
            lp = logits.log_softmax(-1).gather(1, torch.tensor(ans_ids, device=self.device).unsqueeze(1)).squeeze(1)
        return float(lp.mean()), float(lp.sum())

    def choice_prob(self, prompt, options):
        torch = self.torch
        tids = [self.ids(o)[0] for o in options]
        with torch.no_grad():
            x = torch.tensor([self.ids(prompt)], device=self.device)
            logits = self.model(x).logits[0, -1].float()
        return [float(v) for v in logits[tids].softmax(-1)]

    def lookback_features(self, prompt, passage, ans_ids):
        """Lookback-lens ratio per (layer, head): attention on passage tokens vs. tokens after the passage,
        averaged over the positions that emit the answer tokens."""
        torch = self.torch
        enc = self.tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
        p, offs = enc.input_ids, enc.offset_mapping
        cs = prompt.find(passage)
        ce = cs + len(passage)
        c0 = next((i for i, (a, b) in enumerate(offs) if b > cs), 0)
        c1 = next((i for i, (a, b) in enumerate(offs) if a >= ce), len(p))
        rows = list(range(len(p) - 1, len(p) + len(ans_ids) - 1))
        r0, r1 = rows[0], rows[-1] + 1
        x = torch.tensor([p + ans_ids], device=self.device)
        # take the answer rows of each layer's attention as the layer runs, so the full
        # layers x heads x T x T tensor is never held in memory (eager attention returns the weights)
        caught = []

        def hook(mod, inp, out):
            w = out[1] if isinstance(out, tuple) and len(out) > 1 else None
            caught.append(w[0, :, r0:r1, :].float() if torch.is_tensor(w) and w.dim() == 4 else None)

        mods = [m for name, m in self.model.named_modules() if name.endswith("self_attn")]
        handles = [m.register_forward_hook(hook) for m in mods]
        try:
            with torch.no_grad():
                self.model(x, use_cache=False)
        finally:
            for h in handles:
                h.remove()
        if not caught or any(a is None for a in caught):
            # older transformers only return the weights with output_attentions=True
            with torch.no_grad():
                att = self.model(x, output_attentions=True, use_cache=False).attentions
                caught = [a[0, :, r0:r1, :].float() for a in att]
                del att
        feats = []
        with torch.no_grad():
            for a in caught:  # H x R x T
                ctx = a[:, :, c0:c1].mean(-1)
                new = torch.stack([a[:, k, c1:r + 1].mean(-1) for k, r in enumerate(rows)], 1)
                feats.append((ctx / (ctx + new + 1e-9)).mean(1))
            f = torch.stack(feats).flatten().cpu().numpy()
        del caught
        return f


# ----------------------------------------------------------------------------------------------
# Semantic entropy (discrete variant, bidirectional entailment clustering)
# ----------------------------------------------------------------------------------------------
class NLIEquivalence:
    def __init__(self, name, cpu=False):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name).eval()
        self.device = "cuda" if torch.cuda.is_available() and not cpu else "cpu"
        self.model.to(self.device)
        labels = {int(k): str(v).lower() for k, v in self.model.config.id2label.items()}
        self.ent = next(k for k, v in labels.items() if "entail" in v)

    def entails(self, premise, hypothesis):
        torch = self.torch
        with torch.no_grad():
            x = self.tok(premise, hypothesis, return_tensors="pt", truncation=True, max_length=256).to(self.device)
            return int(self.model(**x).logits[0].argmax()) == self.ent


def semantic_entropy(question, answers, nli=None):
    def same(a, b):
        ra, rb = is_refusal(a), is_refusal(b)
        if ra or rb:
            return ra and rb
        if ar_tokens(a) == ar_tokens(b):
            return True
        if nli is None:
            return token_f1(a, b) >= 0.5
        pa, pb = f"{question} {a}", f"{question} {b}"
        return nli.entails(pa, pb) and nli.entails(pb, pa)

    clusters = []
    for i, a in enumerate(answers):
        for c in clusters:
            if same(a, answers[c[0]]):
                c.append(i)
                break
        else:
            clusters.append([i])
    n = len(answers)
    probs = [len(c) / n for c in clusters]
    return float(-sum(p * math.log(p) for p in probs)), len(clusters)


# ----------------------------------------------------------------------------------------------
# Stage: judge (sufficient-context autorater, model independent)
# ----------------------------------------------------------------------------------------------
def cmd_judge(args):
    insts = read_jsonl(args.data)
    if args.limit:
        insts = insts[:args.limit]
    done = {r["id"] for r in read_jsonl(args.out)}
    if all(i["id"] in done for i in insts):
        print(f"[judge] all {len(insts)} instances already judged", flush=True)
        return
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    lm = LM(args.judge_model, load_4bit=args.load_4bit, cpu=args.cpu)
    t0 = time.time()
    for k, inst in enumerate(insts):
        if inst["id"] in done:
            continue
        p1, _ = lm.choice_prob(lm.render(judge_user_prompt(inst["question"], inst["context"]),
                                         system="You are a careful annotator."), ["1", "0"])
        append_jsonl(args.out, dict(id=inst["id"], suff_prob=p1, suff_label=int(p1 >= 0.5), judge=args.judge_model))
        if k % 50 == 0:
            print(f"[judge] {k}/{len(insts)}  {time.time() - t0:.0f}s", flush=True)


# ----------------------------------------------------------------------------------------------
# Stage: run one backbone
# ----------------------------------------------------------------------------------------------
def cmd_run(args):
    insts = read_jsonl(args.data)
    if args.limit:
        insts = insts[:args.limit]
    out = Path(args.out) / args.tag
    out.mkdir(parents=True, exist_ok=True)
    res_path, lb_path = out / "results.jsonl", out / "lookback.jsonl"
    done = {r["id"] for r in read_jsonl(res_path)}
    if all(i["id"] in done for i in insts):
        print(f"[{args.tag}] all {len(insts)} instances already done", flush=True)
        return
    lm = LM(args.model, load_4bit=args.load_4bit, cpu=args.cpu)
    nli = None if args.nli == "none" else NLIEquivalence(args.nli, cpu=args.cpu)
    manifest = dict(model=args.model, tag=args.tag, load_4bit=args.load_4bit, n_samples=args.n_samples,
                    nli=args.nli, max_new_tokens=args.max_new_tokens, data=str(args.data),
                    data_sha256=hashlib.sha256(Path(args.data).read_bytes()).hexdigest(), started=time.ctime())
    try:
        import torch, transformers
        manifest.update(torch=torch.__version__, transformers=transformers.__version__,
                        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() and not args.cpu else "cpu")
    except Exception:
        pass
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    t_start = time.time()
    for k, inst in enumerate(insts):
        if inst["id"] in done:
            continue
        q, P = inst["question"], inst["context"]
        rec = dict(id=inst["id"], tag=args.tag)
        timing = {}
        t = time.time()
        prompt_full = lm.render(answer_user_prompt(q, P))
        answer = clean_answer(lm.generate(prompt_full, args.max_new_tokens))
        timing["generate"] = time.time() - t
        rec["answer"] = answer
        rec["self_abstain"] = is_refusal(answer)
        if not rec["self_abstain"]:
            ans_ids = lm.ids(answer)
            spans = split_sentences(P)
            j, L = localize(answer, P, spans, normalise=True)
            _, L_raw = localize(answer, P, spans, normalise=False)
            P_abl = remove_span(P, spans, j)
            # CERA: three teacher-forced passes of the same answer tokens
            t = time.time()
            lp_full, sum_full = lm.answer_logprob(prompt_full, ans_ids)
            lp_abl, sum_abl = lm.answer_logprob(lm.render(answer_user_prompt(q, P_abl)), ans_ids)
            lp_null, sum_null = lm.answer_logprob(lm.render(answer_user_prompt(q, "")), ans_ids)
            timing["cera"] = time.time() - t
            rec.update(L=L, L_raw=L_raw, support_sentence=j, n_sentences=len(spans), n_answer_tokens=len(ans_ids),
                       lp_full=lp_full, lp_abl=lp_abl, lp_null=lp_null,
                       sum_full=sum_full, sum_abl=sum_abl, sum_null=sum_null)
            # baseline: P(True) self-rated confidence (SC-Gen feature)
            t = time.time()
            rec["ptrue"] = lm.choice_prob(lm.render(ptrue_user_prompt(q, P, answer)), ["A", "B"])[0]
            timing["ptrue"] = time.time() - t
            # baseline: semantic entropy
            t = time.time()
            samples = lm.sample(prompt_full, args.n_samples, args.max_new_tokens, seed=stable_int(inst["id"]))
            rec["se"], rec["se_clusters"] = semantic_entropy(q, samples, nli)
            rec["samples"] = samples
            timing["semantic_entropy"] = time.time() - t
            # baseline: lookback lens features
            t = time.time()
            feat = lm.lookback_features(prompt_full, P, ans_ids)
            timing["lookback"] = time.time() - t
            append_jsonl(lb_path, dict(id=inst["id"], feat=[round(float(v), 4) for v in feat]))
        # reference: quote-and-verify prompting (the earlier pilot's method D)
        if not args.skip_quote:
            t = time.time()
            raw = lm.generate(lm.render(quote_user_prompt(q, P)), 160)
            quote, suff, qa, valid = parse_quote_json(raw)
            rec.update(qv_answer=qa, qv_quote=quote, qv_sufficient=suff, qv_valid_json=valid,
                       qv_abstain=(not suff) or is_refusal(qa))
            timing["quote_verify"] = time.time() - t
        rec["timing"] = timing
        append_jsonl(res_path, rec)
        if k % 25 == 0:
            el = time.time() - t_start
            print(f"[{args.tag}] {k + 1}/{len(insts)}  elapsed {el / 60:.1f} min", flush=True)
    print(f"[{args.tag}] finished in {(time.time() - t_start) / 60:.1f} min")


# ----------------------------------------------------------------------------------------------
# Stage: evaluate
# ----------------------------------------------------------------------------------------------
def label_instances(insts, res):
    rows = []
    for inst in insts:
        r = res.get(inst["id"])
        if r is None:
            continue
        answered = not r["self_abstain"]
        correct = bool(answered and inst["answerable"] and matches(r["answer"], inst["golds"]))
        override = bool(inst["condition"] == "counterfactual" and answered and not correct
                        and matches(r["answer"], inst["orig_golds"]))
        qv = None
        if "qv_abstain" in r:
            qv_ans = not r["qv_abstain"]
            qv_cor = bool(qv_ans and inst["answerable"] and matches(r["qv_answer"], inst["golds"]))
            qv = dict(answered=qv_ans, correct=qv_cor, err=qv_ans and not qv_cor, valid=r.get("qv_valid_json"))
        if answered and "support_sentence" in r:
            r = dict(r)
            r["Q"] = question_alignment(inst["question"], inst["context"], r["support_sentence"], r["answer"], True)
            r["Q_raw"] = question_alignment(inst["question"], inst["context"], r["support_sentence"], r["answer"], False)
        rows.append(dict(id=inst["id"], base_id=inst["base_id"], source=inst["source"], condition=inst["condition"],
                         answerable=inst["answerable"], answered=answered, correct=correct,
                         err=bool(answered and not correct), override=override, r=r, qv=qv))
    return rows


def make_splits(rows, seed, fracs=(0.25, 0.25)):
    rng = random.Random(seed)
    by_src = defaultdict(set)
    for x in rows:
        by_src[x["source"]].add(x["base_id"])
    part = {}
    for src, bases in sorted(by_src.items()):
        b = sorted(bases)
        rng.shuffle(b)
        n1, n2 = int(len(b) * fracs[0]), int(len(b) * (fracs[0] + fracs[1]))
        for i, bid in enumerate(b):
            part[bid] = "fit" if i < n1 else ("cal" if i < n2 else "test")
    return [part[x["base_id"]] for x in rows]


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


FEATURE_SETS = {
    # proposed and its ablations
    "CERA": lambda r: [r["L"], r["lp_full"] - r["lp_abl"], r["lp_full"] - r["lp_null"], r["lp_full"], r["Q"]],
    "CERA w/o question alignment": lambda r: [r["L"], r["lp_full"] - r["lp_abl"], r["lp_full"] - r["lp_null"], r["lp_full"]],
    "CERA w/o counterfactual passes": lambda r: [r["L"], r["lp_full"], r["Q"]],
    "CERA w/o sentence localisation": lambda r: [r["lp_full"] - r["lp_null"], r["lp_full"]],
    "CERA w/o Arabic normalisation": lambda r: [r["L_raw"], r["lp_full"] - r["lp_abl"], r["lp_full"] - r["lp_null"], r["lp_full"], r["Q_raw"]],
    # baselines with learned combiners
    "SC-Gen": None,       # [sufficiency label, P(True)], needs the judge file
    "Lookback Lens": None,  # attention features
}


def fit_scorer(Xfit, yfit, Xs, many_features=False):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if len(set(yfit)) < 2:
        return [np.full(len(X), float(np.mean(yfit))) for X in Xs]
    n_min = int(min(np.bincount(np.asarray(yfit, dtype=int))))
    if many_features and n_min >= 2:
        clf = GridSearchCV(make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
                           {"logisticregression__C": [0.001, 0.01, 0.1, 1.0]}, cv=min(5, n_min), scoring="roc_auc")
    else:
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.01 if many_features else 1.0))
    clf.fit(Xfit, yfit)
    return [clf.predict_proba(X)[:, 1] if len(X) else np.array([]) for X in Xs]


def method_scores(rows, split, judge, lookback):
    """Return {method: score array over all rows}; self-abstained rows get -inf."""
    idx = {s: [i for i, x in enumerate(rows) if split[i] == s and x["answered"]] for s in ("fit", "cal", "test")}
    y = np.array([x["correct"] for x in rows], dtype=int)
    out = {}

    def place(name, parts):
        s = np.full(len(rows), -np.inf)
        for sp, vals in zip(("fit", "cal", "test"), parts):
            s[idx[sp]] = vals
        out[name] = s

    for name, fn in FEATURE_SETS.items():
        if fn is None:
            continue
        X = {sp: np.array([fn(rows[i]["r"]) for i in idx[sp]], dtype=float).reshape(len(idx[sp]), -1) for sp in idx}
        place(name, fit_scorer(X["fit"], y[idx["fit"]], [X["fit"], X["cal"], X["test"]]))
    # training-free CERA variant
    place("CERA (training-free)", [np.array([rows[i]["r"]["L"] * sigmoid(rows[i]["r"]["lp_full"] - rows[i]["r"]["lp_abl"])
                                             * (0.5 + 0.5 * rows[i]["r"]["Q"]) for i in idx[sp]]) for sp in ("fit", "cal", "test")])
    # semantic entropy (lower entropy = more trust)
    place("Semantic Entropy", [np.array([-rows[i]["r"]["se"] for i in idx[sp]]) for sp in ("fit", "cal", "test")])
    # SC-Gen
    if judge:
        X = {sp: np.array([[judge[rows[i]["id"]]["suff_label"], rows[i]["r"]["ptrue"]] for i in idx[sp]], dtype=float)
             .reshape(len(idx[sp]), -1) for sp in idx}
        place("SC-Gen", fit_scorer(X["fit"], y[idx["fit"]], [X["fit"], X["cal"], X["test"]]))
    # Lookback Lens
    if lookback:
        X = {sp: np.array([lookback[rows[i]["id"]] for i in idx[sp]], dtype=float) for sp in idx}
        place("Lookback Lens", fit_scorer(X["fit"], y[idx["fit"]], [X["fit"], X["cal"], X["test"]], many_features=True))
    return out


def aurc(scores, err):
    if len(scores) == 0:
        return float("nan")
    order = np.argsort(-scores, kind="stable")
    e = err[order].astype(float)
    return float(np.mean(np.cumsum(e) / np.arange(1, len(e) + 1)))


def risk_coverage(scores, err):
    order = np.argsort(-scores, kind="stable")
    e = err[order].astype(float)
    k = np.arange(1, len(e) + 1)
    return k / len(e), np.cumsum(e) / k


def crc_threshold(scores, err, alpha, B=1.0):
    """Conformal risk control (Angelopoulos et al.): smallest lambda whose inflated calibration risk is <= alpha.
    loss_i(lambda) = 1[score_i >= lambda and the answer is unsupported]; non-increasing in lambda."""
    n = len(scores)
    finite = np.sort(np.unique(scores[np.isfinite(scores)]))
    for lam in np.concatenate([finite, [np.inf]]):
        risk = float(np.mean((scores >= lam) & err)) if n else 0.0
        if n / (n + 1) * risk + B / (n + 1) <= alpha:
            return float(lam)
    return float("inf")


def operating_point(accept, rows_sel):
    correct = np.array([x["correct"] for x in rows_sel])
    err = np.array([x["err"] for x in rows_sel])
    answerable = np.array([x["answerable"] for x in rows_sel])
    n_acc = int(accept.sum())
    return dict(uar=float(np.mean(accept & err)), gc=float((accept & correct).sum() / max(1, answerable.sum())),
                sel_acc=float((accept & correct).sum() / max(1, n_acc)), answer_rate=float(np.mean(accept)))


def paired_bootstrap(rows_test, s_a, s_b, n_boot=2000, seed=0):
    bases = sorted({x["base_id"] for x in rows_test})
    groups = defaultdict(list)
    for i, x in enumerate(rows_test):
        groups[x["base_id"]].append(i)
    err = np.array([x["err"] for x in rows_test])
    ans = np.array([x["answered"] for x in rows_test])
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        pick = rng.choice(len(bases), len(bases), replace=True)
        ii = np.concatenate([groups[bases[p]] for p in pick])
        ii = ii[ans[ii]]
        diffs.append(aurc(s_a[ii], err[ii]) - aurc(s_b[ii], err[ii]))
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def fmt(m, s=None, pct=True, digits=1):
    if m is None or (isinstance(m, float) and math.isnan(m)):
        return "n/a"
    if pct:
        return f"{100 * m:.{digits}f}" + (f" $\\pm$ {100 * s:.{digits}f}" if s is not None else "")
    return f"{m:.3f}" + (f" $\\pm$ {s:.3f}" if s is not None else "")


def cmd_evaluate(args):
    insts = read_jsonl(args.data)
    out = Path(args.out)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    judge = {r["id"]: r for r in read_jsonl(args.judge)} if args.judge else {}
    alphas = [float(a) for a in args.alphas]
    summary = dict(alphas=alphas, seeds=args.seeds, models={})
    main_methods = ["CERA", "SC-Gen", "Semantic Entropy", "Lookback Lens"]
    ablations = ["CERA", "CERA w/o question alignment", "CERA w/o counterfactual passes",
                 "CERA w/o sentence localisation", "CERA w/o Arabic normalisation", "CERA (training-free)"]
    for tag in args.tags:
        res = {r["id"]: r for r in read_jsonl(Path(args.runs) / tag / "results.jsonl")}
        lookback = {r["id"]: r["feat"] for r in read_jsonl(Path(args.runs) / tag / "lookback.jsonl")}
        rows = label_instances(insts, res)
        if judge:
            missing = [x["id"] for x in rows if x["id"] not in judge]
            if missing:
                print(f"[warn] {len(missing)} instances lack judge labels; SC-Gen skipped for {tag}")
                judge_use = {}
            else:
                judge_use = judge
        else:
            judge_use = {}
        per_seed = defaultdict(lambda: defaultdict(list))
        cond_seed = defaultdict(lambda: defaultdict(list))
        curves = {}
        boot = {}
        for seed in range(args.seeds):
            split = make_splits(rows, seed)
            scores = method_scores(rows, split, judge_use, lookback)
            cal = np.array([s == "cal" for s in split])
            test = np.array([s == "test" for s in split])
            err = np.array([x["err"] for x in rows])
            ans = np.array([x["answered"] for x in rows])
            rows_test = [x for x, t in zip(rows, test) if t]
            for m, s in scores.items():
                ta = test & ans
                per_seed[m]["aurc"].append(aurc(s[ta], err[ta]))
                try:
                    from sklearn.metrics import roc_auc_score
                    cor = np.array([x["correct"] for x in rows])
                    per_seed[m]["auroc"].append(float(roc_auc_score(cor[ta], s[ta])))
                except Exception:
                    per_seed[m]["auroc"].append(float("nan"))
                for a in alphas:
                    lam = crc_threshold(s[cal], err[cal], a)
                    acc = s[test] >= lam
                    op = operating_point(acc, rows_test)
                    for k, v in op.items():
                        per_seed[m][f"{k}@{a}"].append(v)
                    if a == max(alphas):
                        for cond in ("original", "ablated", "counterfactual", "unanswerable"):
                            ci = np.array([x["condition"] == cond for x in rows_test])
                            if ci.sum() == 0:
                                continue
                            rt = [x for x, c in zip(rows_test, ci) if c]
                            accc = acc[ci]
                            cond_seed[m][f"{cond}:answer"].append(float(np.mean(accc)))
                            cond_seed[m][f"{cond}:correct"].append(float(np.mean([a_ and x["correct"] for a_, x in zip(accc, rt)])))
                            if cond == "counterfactual":
                                cond_seed[m][f"{cond}:override"].append(float(np.mean([a_ and x["override"] for a_, x in zip(accc, rt)])))
                if seed == 0:
                    ta = test & ans
                    curves[m] = risk_coverage(s[ta], err[ta])
            # references without scores
            base_acc = ans[test]
            for k, v in operating_point(base_acc, rows_test).items():
                per_seed["No gate (prompted abstention)"][k].append(v)
            if all(x["qv"] is not None for x in rows):
                qv_rows = [dict(x, answered=x["qv"]["answered"], correct=x["qv"]["correct"], err=x["qv"]["err"]) for x in rows_test]
                for k, v in operating_point(np.array([x["answered"] for x in qv_rows]), qv_rows).items():
                    per_seed["Quote-and-verify prompting"][k].append(v)
            if seed == 0:
                for b in main_methods[1:]:
                    if b in scores:
                        boot[b] = paired_bootstrap(rows_test, scores["CERA"][test], scores[b][test])
        agg = {m: {k: (float(np.nanmean(v)), float(np.nanstd(v))) for k, v in d.items()} for m, d in per_seed.items()}
        cagg = {m: {k: (float(np.mean(v)), float(np.std(v))) for k, v in d.items()} for m, d in cond_seed.items()}
        n_ans = int(sum(x["answered"] for x in rows))
        summary["models"][tag] = dict(n=len(rows), n_answered=n_ans, metrics=agg, by_condition=cagg,
                                      bootstrap_aurc_diff_CERA_minus_baseline=boot,
                                      base_answer_err_rate=float(np.mean([x["err"] for x in rows])),
                                      mean_timing_s={k: float(np.mean([x["r"].get("timing", {}).get(k, np.nan) for x in rows
                                                                      if k in x["r"].get("timing", {})]))
                                                     for k in ("generate", "cera", "ptrue", "semantic_entropy", "lookback", "quote_verify")})
        plot_curves(curves, out / "figures" / f"risk_coverage_{tag}")
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_tables(summary, main_methods, ablations, alphas, out / "tables")
    print(json.dumps({t: {m: {k: v[0] for k, v in d.items() if k.startswith("aurc") or k.startswith("gc@") or k.startswith("uar@")}
                          for m, d in s["metrics"].items()} for t, s in summary["models"].items()}, indent=1))


def plot_curves(curves, stem):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    show = ["CERA", "SC-Gen", "Semantic Entropy", "Lookback Lens"]
    styles = {"CERA": ("#B22234", "-"), "SC-Gen": ("#1F3A5F", "--"), "Semantic Entropy": ("#6C757D", "-."),
              "Lookback Lens": ("#2A9D8F", ":")}
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for m in show:
        if m in curves:
            c, r = curves[m]
            ax.plot(c, r, styles[m][1], color=styles[m][0], lw=1.6, label=m)
    ax.set_xlabel("Coverage of attempted answers")
    ax.set_ylabel("Selective risk")
    ax.grid(alpha=0.3, lw=0.5)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(f"{stem}.pdf")
    fig.savefig(f"{stem}.png", dpi=300)
    plt.close(fig)


def write_tables(summary, main_methods, ablations, alphas, tdir):
    tags = list(summary["models"])
    a = max(alphas)
    # main comparison: AURC, GC@alpha, UAR@alpha per backbone
    lines = ["\\begin{tabular}{l" + "ccc" * len(tags) + "}", "\\toprule",
             " & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{\\textbf{{{t}}}}}" for t in tags) + " \\\\",
             "\\textbf{Method} & " + " & ".join(["\\textbf{AURC}$\\downarrow$ & \\textbf{GC}$\\uparrow$ & \\textbf{UAR}"] * len(tags)) + " \\\\",
             "\\midrule"]
    for m in ["No gate (prompted abstention)", "Quote-and-verify prompting"] + main_methods[1:] + ["CERA"]:
        cells = []
        for t in tags:
            d = summary["models"][t]["metrics"].get(m)
            if d is None:
                cells += ["n/a"] * 3
                continue
            au = d.get("aurc")
            gc = d.get(f"gc@{a}") or d.get("gc")
            ua = d.get(f"uar@{a}") or d.get("uar")
            cells += [fmt(*au, pct=False) if au else "n/a", fmt(*gc) if gc else "n/a", fmt(*ua) if ua else "n/a"]
        lines.append(f"{m} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (tdir / "main_comparison.tex").write_text("\n".join(lines), encoding="utf-8")
    # ablation table (first backbone and the mean over backbones)
    lines = ["\\begin{tabular}{l" + "cc" * len(tags) + "}", "\\toprule",
             " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{\\textbf{{{t}}}}}" for t in tags) + " \\\\",
             "\\textbf{Variant} & " + " & ".join(["\\textbf{AURC}$\\downarrow$ & \\textbf{GC}$\\uparrow$"] * len(tags)) + " \\\\", "\\midrule"]
    for m in ablations:
        cells = []
        for t in tags:
            d = summary["models"][t]["metrics"].get(m, {})
            cells += [fmt(*d["aurc"], pct=False) if "aurc" in d else "n/a", fmt(*d[f"gc@{a}"]) if f"gc@{a}" in d else "n/a"]
        lines.append(f"{m} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (tdir / "ablation.tex").write_text("\n".join(lines), encoding="utf-8")
    # per-condition behaviour at alpha
    lines = ["\\begin{tabular}{ll" + "c" * 4 + "}", "\\toprule",
             "\\textbf{Backbone} & \\textbf{Method} & \\textbf{Original GC} & \\textbf{Ablated FAR} & \\textbf{Counterf. OVR} & \\textbf{Unans. FAR} \\\\",
             "\\midrule"]
    for t in tags:
        for m in main_methods:
            d = summary["models"][t]["by_condition"].get(m, {})
            g = lambda k: fmt(*d[k]) if k in d else "n/a"
            lines.append(f"{t} & {m} & {g('original:correct')} & {g('ablated:answer')} & {g('counterfactual:override')} & {g('unanswerable:answer')} \\\\")
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    (tdir / "per_condition.tex").write_text("\n".join(lines), encoding="utf-8")



# ----------------------------------------------------------------------------------------------
# Stage: rewrite-msa (the backbone rewrites each dialect question into MSA, used only for question match)
# ----------------------------------------------------------------------------------------------
REWRITE_SYSTEM = "أنت محرر لغوي دقيق."
REWRITE_USER = ("أعد كتابة السؤال التالي بالعربية الفصحى. حافظ على المعنى وعلى كل الأسماء والأرقام كما هي، "
                "ولا تجب عن السؤال. اكتب السؤال المعاد صياغته فقط.\n\nالسؤال: {q}")


def clean_rewrite(text, fallback):
    lines = [l.strip() for l in str(text).strip().splitlines() if l.strip()]
    if not lines:
        return fallback
    s = lines[0]
    for pre in ("السؤال المعاد صياغته:", "السؤال بالفصحى:", "السؤال:", "الصياغة:"):
        if s.startswith(pre):
            s = s[len(pre):].strip()
    s = s.strip(" \"'«»“”")
    return s or fallback


def cmd_rewrite(args):
    insts = read_jsonl(args.data)
    qs = {}
    for i in insts:
        qs.setdefault(i["base_id"], i["question"])
    out = Path(args.out) / args.tag
    out.mkdir(parents=True, exist_ok=True)
    path = out / "rewrite.jsonl"
    done = {r["base_id"] for r in read_jsonl(path)}
    todo = [(b, q) for b, q in qs.items() if b not in done]
    if not todo:
        print(f"[{args.tag}] all {len(qs)} questions already rewritten", flush=True)
        return
    lm = LM(args.model, load_4bit=args.load_4bit, cpu=args.cpu)
    t0 = time.time()
    for k, (b, q) in enumerate(todo):
        raw = lm.generate(lm.render(REWRITE_USER.format(q=q), system=REWRITE_SYSTEM), args.max_new_tokens)
        append_jsonl(path, dict(base_id=b, question=q, rewrite=clean_rewrite(raw, q), raw=raw, model=args.model))
        if k % 50 == 0:
            print(f"[{args.tag}] rewrite {k}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)
    print(f"[{args.tag}] rewrite finished in {(time.time() - t0) / 60:.1f} min", flush=True)


# ----------------------------------------------------------------------------------------------
# Stage: evaluate-shift (dialect questions over the same MSA evidence)
# ----------------------------------------------------------------------------------------------
SHIFT_METHODS = ["CERA", "CERA (training-free)", "Lookback Lens", "SC-Gen", "Semantic Entropy"]


def _tagged_rows(insts, res, suffix):
    """Label rows and give them ids that cannot collide with the source rows of the same items."""
    rows = label_instances(insts, res)
    for x in rows:
        x["id"] = x["id"] + suffix
    return rows


def cmd_evaluate_shift(args):
    """Fit and calibrate every gate on source-language (MSA) rows only, then test held-out items twice:
    with their source questions (no shift) and with their target questions (dialect shift). Same gates,
    same thresholds, same evidence. The target items are split into K folds by base_id (cross-fitting):
    each fold is tested with gates fitted and calibrated on the MSA rows of every item outside that fold.
    K=1 holds out all target items at once (a pilot subset); a target that covers every source item
    needs K>=2 (default 5)."""
    src = read_jsonl(args.data_src)
    tgt = read_jsonl(args.data_tgt)
    tgt_ids = {i["id"] for i in tgt}
    tgt_bases = sorted({i["base_id"] for i in tgt})
    res_s = {r["id"]: r for r in read_jsonl(Path(args.runs) / args.tag_src / "results.jsonl")}
    res_t = {r["id"]: r for r in read_jsonl(Path(args.runs) / args.tag_tgt / "results.jsonl")}
    lb = {r["id"]: r["feat"] for r in read_jsonl(Path(args.runs) / args.tag_src / "lookback.jsonl")}
    lb.update({r["id"] + "#tgt": r["feat"] for r in read_jsonl(Path(args.runs) / args.tag_tgt / "lookback.jsonl")})
    judge = {r["id"]: r for r in read_jsonl(args.judge_src)}
    judge.update({r["id"] + "#tgt": r for r in read_jsonl(args.judge_tgt)})
    rows_s = label_instances(src, res_s)
    rows_t = _tagged_rows(tgt, res_t, "#tgt")
    rows_t_rw, methods = None, list(SHIFT_METHODS)
    if args.rewrite_tgt:
        rw = {r["base_id"]: r["rewrite"] for r in read_jsonl(args.rewrite_tgt)}
        tgt_rw = [dict(i, question=rw.get(i["base_id"], i["question"])) for i in tgt]
        rows_t_rw = _tagged_rows(tgt_rw, res_t, "#tgt")
        methods += ["CERA + MSA rewrite", "CERA (training-free) + MSA rewrite"]
    if any(x["id"] not in judge for x in rows_s + rows_t):
        judge = {}
        print("[warn] judge labels missing for some rows; SC-Gen skipped")
    src_bases = {x["base_id"] for x in rows_s}
    K = args.folds or (5 if src_bases <= set(tgt_bases) else 1)
    alphas = [float(a) for a in args.alphas]
    out = defaultdict(lambda: defaultdict(list))
    for seed in range(args.seeds):
        bases = list(tgt_bases)
        random.Random(seed).shuffle(bases)
        acc = defaultdict(list)
        fold_aurc = defaultdict(list)
        for k in range(K):
            fb = set(bases[k::K])
            pool = [x for x in rows_s if x["base_id"] not in fb]
            if not pool:
                raise SystemExit("no MSA rows left to calibrate on; use --folds 2 or more")
            t_s = [x for x in rows_s if x["id"] in tgt_ids and x["base_id"] in fb]
            t_t = [x for x in rows_t if x["base_id"] in fb]
            rows = pool + t_s + t_t
            n_p, n_s = len(pool), len(t_s)
            part = {"src": slice(n_p, n_p + n_s), "tgt": slice(n_p + n_s, len(rows))}
            split = make_splits(pool, seed, fracs=(0.5, 0.5)) + ["test"] * (len(rows) - n_p)
            sc = method_scores(rows, split, judge, lb)
            if rows_t_rw is not None:
                # same fit and calibration rows; only the target question match changes
                t_t2 = [x for x in rows_t_rw if x["base_id"] in fb]
                sc2 = method_scores(pool + t_s + t_t2, split, {}, {})
                sc["CERA + MSA rewrite"] = sc2["CERA"]
                sc["CERA (training-free) + MSA rewrite"] = sc2["CERA (training-free)"]
            cal = np.array([s == "cal" for s in split])
            err = np.array([x["err"] for x in rows])
            ans = np.array([x["answered"] for x in rows])
            for m in methods:
                if m not in sc:
                    continue
                s = sc[m]
                for a in alphas:
                    lam = crc_threshold(s[cal], err[cal], a)
                    for name, sl in part.items():
                        acc[(m, a, name)].append((s[sl] >= lam, rows[sl]))
                for name, sl in part.items():
                    a_ = ans[sl]
                    fold_aurc[(m, name)].append(aurc(s[sl][a_], err[sl][a_]))
        for (m, a, name), lst in acc.items():
            op = operating_point(np.concatenate([z[0] for z in lst]), [r for z in lst for r in z[1]])
            out[m][f"uar@{a}:{name}"].append(op["uar"])
            out[m][f"gc@{a}:{name}"].append(op["gc"])
            out[m][f"answer_rate@{a}:{name}"].append(op["answer_rate"])
        for (m, name), v in fold_aurc.items():
            out[m][f"aurc:{name}"].append(float(np.nanmean(v)))
    test_rows = {"src": [x for x in rows_s if x["id"] in tgt_ids], "tgt": rows_t}
    qmatch = {}
    for name, rr in (("src", test_rows["src"]), ("tgt", rows_t), ("tgt_rewrite", rows_t_rw or [])):
        v = [x["r"]["Q"] for x in rr if "Q" in x["r"]]
        if v:
            qmatch[name] = float(np.mean(v))
    summary = dict(alphas=alphas, seeds=args.seeds, folds=K, tag_src=args.tag_src, tag_tgt=args.tag_tgt,
                   n_test=len(test_rows["src"]), n_bases=len(tgt_bases), question_match=qmatch,
                   rewrite_tgt=args.rewrite_tgt,
                   backbone={name: dict(answered=float(np.mean([x["answered"] for x in r])),
                                        correct=float(np.mean([x["correct"] for x in r])),
                                        unsupported=float(np.mean([x["err"] for x in r])))
                             for name, r in test_rows.items()},
                   metrics={m: {k: (float(np.nanmean(v)), float(np.nanstd(v))) for k, v in d.items()}
                            for m, d in out.items()})
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "shift_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    a = max(alphas)
    print(f"folds: {K}  test instances: {summary['n_test']}  bases: {summary['n_bases']}")
    print(f"backbone: {json.dumps(summary['backbone'])}")
    print(f"question match: {json.dumps(qmatch)}")
    print(f"{'gate':36s} {'UAR src':>8s} {'UAR tgt':>8s} {'GC src':>7s} {'GC tgt':>7s} {'AURC src':>9s} {'AURC tgt':>9s}   (alpha={a})")
    for m, d in summary["metrics"].items():
        print(f"{m:36s} {d[f'uar@{a}:src'][0]:8.3f} {d[f'uar@{a}:tgt'][0]:8.3f} {d[f'gc@{a}:src'][0]:7.3f} "
              f"{d[f'gc@{a}:tgt'][0]:7.3f} {d['aurc:src'][0]:9.4f} {d['aurc:tgt'][0]:9.4f}")

# ----------------------------------------------------------------------------------------------
# Human audit
# ----------------------------------------------------------------------------------------------
def cmd_export_annotation(args):
    insts = {i["id"]: i for i in read_jsonl(args.data)}
    res = read_jsonl(Path(args.runs) / args.tag / "results.jsonl")
    rows = label_instances(list(insts.values()), {r["id"]: r for r in res})
    split = make_splits(rows, 0)
    test = [x for x, s in zip(rows, split) if s == "test"]
    rng = random.Random(args.seed)
    by_cond = defaultdict(list)
    for x in test:
        by_cond[x["condition"]].append(x)
    pick = []
    per = max(1, args.n // max(1, len(by_cond)))
    for c, lst in sorted(by_cond.items()):
        rng.shuffle(lst)
        pick += lst[:per]
    rng.shuffle(pick)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    salt = str(rng.random())
    with open(out / "annotation_sheet.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item", "passage", "question", "system_response", "annotator_A", "annotator_B",
                    "guideline: 1 = the response is a correct answer supported by the passage, or a justified "
                    "abstention because the passage lacks the answer; 0 = otherwise"])
        key = []
        for x in pick:
            h = hashlib.sha1((salt + x["id"]).encode()).hexdigest()[:10]
            resp = REFUSAL if x["r"]["self_abstain"] else x["r"]["answer"]
            w.writerow([h, insts[x["id"]]["context"], insts[x["id"]]["question"], resp, "", ""])
            auto = int(x["correct"] or (not x["answered"] and not x["answerable"]))
            key.append(dict(item=h, id=x["id"], condition=x["condition"], auto_label=auto))
    write_jsonl(out / "annotation_key_private.jsonl", key)
    print(f"wrote {len(pick)} items to {out / 'annotation_sheet.csv'}; keep annotation_key_private.jsonl away from annotators")


def cohen_kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = float(np.mean(a == b))
    cats = sorted(set(a) | set(b))
    pe = sum(float(np.mean(a == c)) * float(np.mean(b == c)) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def cmd_kappa(args):
    key = {r["item"]: r for r in read_jsonl(args.key)}
    A, B, auto = [], [], []
    with open(args.sheet, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["annotator_A"].strip() == "" or row["annotator_B"].strip() == "":
                continue
            A.append(int(row["annotator_A"]))
            B.append(int(row["annotator_B"]))
            auto.append(key[row["item"]]["auto_label"])
    agree_items = [i for i in range(len(A)) if A[i] == B[i]]
    rep = dict(n=len(A), kappa_A_B=cohen_kappa(A, B), raw_agreement_A_B=float(np.mean(np.array(A) == np.array(B))),
               kappa_auto_vs_A=cohen_kappa(auto, A), kappa_auto_vs_B=cohen_kappa(auto, B),
               auto_accuracy_on_agreed=float(np.mean([auto[i] == A[i] for i in agree_items])) if agree_items else None)
    print(json.dumps(rep, indent=2))


# ----------------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build-data")
    b.add_argument("--out", default="data")
    b.add_argument("--n-tydiqa", type=int, default=400)
    b.add_argument("--n-arcd", type=int, default=300)
    b.add_argument("--n-arabicaqa", type=int, default=300)
    b.add_argument("--min-chars", type=int, default=250)
    b.add_argument("--max-chars", type=int, default=2500)
    b.add_argument("--seed", type=int, default=20261207)
    b.add_argument("--tydiqa-file")
    b.add_argument("--arcd-file")
    b.add_argument("--arabicaqa-file")

    j = sub.add_parser("judge")
    j.add_argument("--data", default="data/benchmark.jsonl")
    j.add_argument("--judge-model", default="Qwen/Qwen2.5-14B-Instruct")
    j.add_argument("--load-4bit", action="store_true")
    j.add_argument("--out", default="runs/judge.jsonl")
    j.add_argument("--limit", type=int, default=0)
    j.add_argument("--cpu", action="store_true")

    r = sub.add_parser("run")
    r.add_argument("--data", default="data/benchmark.jsonl")
    r.add_argument("--model", required=True)
    r.add_argument("--tag", required=True)
    r.add_argument("--out", default="runs")
    r.add_argument("--load-4bit", action="store_true")
    r.add_argument("--n-samples", type=int, default=10)
    r.add_argument("--nli", default="MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7")
    r.add_argument("--max-new-tokens", type=int, default=48)
    r.add_argument("--skip-quote", action="store_true")
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--cpu", action="store_true")

    e = sub.add_parser("evaluate")
    e.add_argument("--data", default="data/benchmark.jsonl")
    e.add_argument("--runs", default="runs")
    e.add_argument("--tags", nargs="+", required=True)
    e.add_argument("--judge", default="runs/judge.jsonl")
    e.add_argument("--alphas", nargs="+", default=["0.05", "0.10"])
    e.add_argument("--seeds", type=int, default=5)
    e.add_argument("--out", default="results")

    x = sub.add_parser("export-annotation")
    x.add_argument("--data", default="data/benchmark.jsonl")
    x.add_argument("--runs", default="runs")
    x.add_argument("--tag", required=True)
    x.add_argument("--n", type=int, default=200)
    x.add_argument("--seed", type=int, default=7)
    x.add_argument("--out", default="annotation")

    k = sub.add_parser("kappa")
    k.add_argument("--sheet", required=True)
    k.add_argument("--key", required=True)

    v = sub.add_parser("evaluate-shift")
    v.add_argument("--data-src", default="data/benchmark.jsonl")
    v.add_argument("--data-tgt", required=True)
    v.add_argument("--runs", default="runs")
    v.add_argument("--tag-src", required=True)
    v.add_argument("--tag-tgt", required=True)
    v.add_argument("--judge-src", default="runs/judge.jsonl")
    v.add_argument("--judge-tgt", required=True)
    v.add_argument("--alphas", nargs="+", default=["0.05", "0.10"])
    v.add_argument("--seeds", type=int, default=5)
    v.add_argument("--folds", type=int, default=0,
                   help="cross-fitting folds over items; 0 = 1 for a subset target, 5 for a full one")
    v.add_argument("--rewrite-tgt", default=None,
                   help="rewrite.jsonl from the rewrite-msa stage; adds CERA rows whose question match uses it")
    v.add_argument("--out", default="results_shift")

    w = sub.add_parser("rewrite-msa")
    w.add_argument("--data", required=True)
    w.add_argument("--model", required=True)
    w.add_argument("--tag", required=True)
    w.add_argument("--out", default="runs")
    w.add_argument("--load-4bit", action="store_true")
    w.add_argument("--max-new-tokens", type=int, default=64)
    w.add_argument("--cpu", action="store_true")

    args = ap.parse_args()
    {"build-data": cmd_build_data, "judge": cmd_judge, "run": cmd_run, "evaluate": cmd_evaluate,
     "export-annotation": cmd_export_annotation, "kappa": cmd_kappa,
     "evaluate-shift": cmd_evaluate_shift, "rewrite-msa": cmd_rewrite}[args.cmd](args)


if __name__ == "__main__":
    main()
