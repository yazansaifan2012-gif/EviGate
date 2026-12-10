"""Dialect-robust question overlap psi_r (drop-in replacement for Q = psi in EviGate).

Definition (frozen on the dev split, 2026-12-10)
    content(x)  = the paper's content tokens of x: C.ar_tokens(x), length >= 2, not in C.ar_stopwords()
    K(q, P, a)  = { w in content(q) \\ content(a) :  df(w) >= MIN_DF  or  w occurs in P }
    psi_r(q, P, j, a) = | K  ∩  (content(s_j) \\ content(a)) |  /  | K |        (0 if K is empty or j invalid)
where s_j is the support sentence, df(w) is the number of MSA passages of the benchmark collection that
contain the normalised SURFACE form of w (C.normalize_ar, before article stripping), and MIN_DF = 3.
It is the paper's psi with one extra rule: a question word that the MSA passage collection (almost) never
uses and that is absent from the passage at hand is not evidence about the passage, so it is left out of
the denominator instead of being counted as "not covered".

Label-free and oracle-free: the only resource is a document-frequency table of the benchmark's MSA
passages (unlabelled text). No question, gold answer, correctness label, Gulf text, `question_msa` field,
Gulf lexicon or per-item lookup is used. Deterministic, CPU only.

Usage
    from psi_robust import psi_robust          # table is built lazily on first call (or call build())
    psi_robust(question, passage, j, answer) -> float in [0, 1]
"""
import os
from collections import Counter

MIN_DF = 3
_STATE = {}


def build(contexts=None, cera=None):
    """Build the surface document-frequency table from MSA passages only.
    contexts: iterable of MSA passages (default: the contexts of evlib.SRC); cera: the cera_arqa module."""
    if contexts is None or cera is None:
        import sys
        if os.path.dirname(os.path.abspath(__file__)) not in sys.path:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import evlib as E          # read-only use: E.SRC contexts and E.C text utilities
        cera = cera or E.C
        if contexts is None:
            contexts = [i["context"] for i in E.SRC]
    df = Counter()
    for c in sorted(set(contexts)):
        df.update(set(cera.normalize_ar(c).split()))
    _STATE.update(C=cera, df=df, n_docs=len(set(contexts)), stop=cera.ar_stopwords())
    return _STATE


def _content(text):
    """{paper token: set of normalised surface forms} for the content words of text."""
    C, stop = _STATE["C"], _STATE["stop"]
    out = {}
    for s in C.normalize_ar(text).split():
        t = C.stem_token(s)
        if len(t) >= 2 and t not in stop:
            out.setdefault(t, set()).add(s)
    return out


def kept_question_words(question, passage, answer, min_df=None):
    """(kept, dropped) paper tokens of the question after the membership rule (answer words excluded)."""
    if not _STATE:
        build()
    k = MIN_DF if min_df is None else min_df
    C, df = _STATE["C"], _STATE["df"]
    ans = set(_content(answer))
    pas_surf = set(C.normalize_ar(passage).split())
    pas_tok = {C.stem_token(s) for s in pas_surf}
    kept, dropped = set(), set()
    for t, surfs in _content(question).items():
        if t in ans:
            continue
        if t in pas_tok or any(s in pas_surf or df.get(s, 0) >= k for s in surfs):
            kept.add(t)
        else:
            dropped.add(t)
    return kept, dropped


def psi_robust(question, passage, j, answer, min_df=None):
    if not _STATE:
        build()
    C = _STATE["C"]
    spans = C.split_sentences(passage)
    if j is None or j < 0 or j >= len(spans):
        return 0.0
    kept, _ = kept_question_words(question, passage, answer, min_df)
    if not kept:
        return 0.0
    s, e = spans[j]
    sent = set(_content(passage[s:e])) - set(_content(answer))
    return len(kept & sent) / len(kept)
