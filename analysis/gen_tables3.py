"""LaTeX table rows from final3_{all,dev,confirm}.json and final2_extra.json. Every number comes from these files."""
import json, os
R = json.load(open("final3_all.json")); X = json.load(open("final2_extra.json"))
RD = json.load(open("final3_dev.json")); RC = json.load(open("final3_confirm.json"))
OLD = os.environ.get("OLD_TABLES", "tables_v1"); OUT = "tables_new"; os.makedirs(OUT, exist_ok=True)
TAGS = [("Qwen7B", "Qwen2.5-7B"), ("ALLaM7B", "ALLaM-7B"), ("Qwen14B", "Qwen2.5-14B")]
EG, TF, ER = "\\evg{}", "\\evg{}-TF", "\\evg{}-R"
sgn = lambda v, d=1: ("$-$" if v < 0 else "$+$") + f"{abs(v):.{d}f}"
ci = lambda t: f"{sgn(100*t[0])} [{sgn(100*t[1])}, {sgn(100*t[2])}]"
pc = lambda t: f"{100*t[0]:.1f}"
pci = lambda t: f"{100*t[0]:.1f} [{100*t[1]:.1f}, {100*t[2]:.1f}]"
ms = lambda t: f"{100*t[0]:.1f} $\\pm$ {100*t[1]:.1f}"
def w(name, lines): open(f"{OUT}/tab_{name}.tex", "w").write("\n".join(lines) + "\n")
m = lambda tag, g, RR=R: RR[tag]["msa"]["metrics"][g]
d = lambda tag, g, a, sub=None, RR=R: RR[tag]["dia"]["metrics"][(f"{sub}|" if sub else "") + f"{g}@{a}"]

old = open(f"{OLD}/tab_MAIN.tex").read().strip().split("\n")[:2]
rows = list(old)
for g, lab in [("SC-Gen", "SC-Gen~\\cite{joren2025}"), ("Semantic Entropy", "SE~\\cite{farquhar2024}"), ("Lookback Lens", "Lookback Lens~\\cite{chuang2024}"), ("EviGate-TF", TF), ("EviGate", EG), ("EviGate-R", ER), ("EviGate+LL", EG + " + Lookback Lens")]:
    rows.append(lab + " & " + " & ".join(f"{m(t,g)['aurc_all'][0]:.4f} & {ms(m(t,g)['gc@0.1'])} & {ms(m(t,g)['uar@0.1'])}" for t, _ in TAGS) + "\\\\")
w("MAIN", rows)
w("ORIG", [lab + " & " + " & ".join(f"{m(t,g)['aurc_all'][0]:.4f} & {m(t,g)['aurc_original'][0]:.4f}" for t, _ in TAGS) + "\\\\"
           for g, lab in [("phi* only", "$\\phi^\\star$ only"), ("SC-Gen", "SC-Gen"), ("Semantic Entropy", "SE"), ("Lookback Lens", "Lookback Lens"), ("EviGate-TF", TF), ("EviGate", EG)]])
def shift(a, gates, sub=None, aurc=False):
    out = []
    for k, (t, name) in enumerate(TAGS):
        for j, (g, lab) in enumerate(gates):
            x = d(t, g, a, sub)
            line = (f"\\multirow{{{len(gates)}}}{{*}}{{{name}}}" if j == 0 else "") + f" & {lab} & {pc(x['uar_src'])} & {pci(x['uar_tgt'])} & {ci(x['uar_diff'])} & {pc(x['gc_src'])} & {pc(x['gc_tgt'])} & {ci(x['gc_diff'])}"
            if aurc:
                p = R[t]["dia"]["aurc_pairs"][f"{g}: Gulf - MSA"]
                line += f" & {sgn(p['diff'],3)} [{sgn(p['lo'],3)}, {sgn(p['hi'],3)}]"
            out.append(line + "\\\\")
        if k < 2: out.append("\\midrule")
    return out
G5 = [("SC-Gen", "SC-Gen"), ("Semantic Entropy", "SE"), ("Lookback Lens", "Lookback Lens"), ("EviGate-TF", TF), ("EviGate", EG)]
w("SHIFT10", shift("0.1", G5 + [("EviGate-R", ER)], aurc=True))
w("SHIFT05", shift("0.05", [G5[0], G5[2], G5[3], G5[4], ("EviGate-R", ER)]))
w("MARKER10", shift("0.1", G5 + [("EviGate-R", ER)], sub="marker"))
out = []
for k, (t, name) in enumerate(TAGS):
    for j, (g, lab) in enumerate([("EviGate", EG + " ($\\psi$)"), ("EviGate-R", ER + " ($\\psi_r$)"), ("w/o overlap", EG + " without overlap")]):
        a5, a10 = d(t, g, "0.05"), d(t, g, "0.1")
        out.append((f"\\multirow{{3}}{{*}}{{{name}}}" if j == 0 else "") + f" & {lab} & {pc(a5['uar_tgt'])} & {ci(a5['uar_diff'])} & {pc(a5['gc_src'])} & {ci(a5['gc_diff'])} & {pc(a10['uar_tgt'])} & {ci(a10['uar_diff'])} & {pc(a10['gc_src'])} & {ci(a10['gc_diff'])}\\\\")
    if k < 2: out.append("\\midrule")
w("PSI", out)
w("ABL", [lab + " & " + " & ".join(f"{m(t,g)['aurc_all'][0]:.4f} & {pc(m(t,g)['gc@0.1'])}" for t, _ in TAGS) + "\\\\"
          for g, lab in [("EviGate", EG), ("EviGate-R", "With robust overlap $\\psi_r$ (" + ER + ")"), ("w/o overlap", "Without question overlap"), ("w/o removal passes", "Without evidence-removal passes"),
                         ("w/o localisation", "Without sentence localisation"), ("w/o normalisation", "Without Arabic normalisation"), ("EviGate-TF", TF + ", Eq.~\\eqref{eq:score0}")]])
out = []
for k, (t, name) in enumerate(TAGS):
    for j, (g, lab) in enumerate([("SC-Gen", "SC-Gen"), ("Semantic Entropy", "SE"), ("Lookback Lens", "Lookback Lens"), ("EviGate", EG)]):
        x = m(t, g)
        out.append((f"\\multirow{{4}}{{*}}{{{name}}}" if j == 0 else "") + f" & {lab} & {pc(x['gc@0.1|original'])} & {pc(x['release@0.1|ablated'])} & {pc(x['override@0.1|counterfactual'])} & {pc(x['release@0.1|unanswerable'])}\\\\")
    if k < 2: out.append("\\midrule")
w("COND", out)
# held-out confirmation of EviGate-R: dev and confirm halves, alpha = 0.05
out = []
for k, (t, name) in enumerate(TAGS):
    j = 0
    for split, RR in (("Dev", RD), ("Confirm", RC)):
        for g, lab in (("EviGate", EG), ("EviGate-R", ER)):
            x = d(t, g, "0.05", RR=RR); a = RR[t]["dia"]["aurc"][g]
            out.append((f"\\multirow{{4}}{{*}}{{{name}}}" if j == 0 else "") + f" & {split} & {lab} & {a['src']:.4f} & {a['tgt']:.4f} & {pc(x['uar_src'])} & {pci(x['uar_tgt'])} & {ci(x['uar_diff'])} & {pc(x['gc_src'])} & {pc(x['gc_tgt'])} & {ci(x['gc_diff'])}\\\\")
            j += 1
    if k < 2: out.append("\\midrule")
w("DEVCONF", out)
# verified-label subset (strict): alpha 0.10; names in final2_extra: "EviGate plain" = EviGate, "EviGate" = EviGate-R
out = []
VG = [("SC-Gen", "SC-Gen"), ("Semantic Entropy", "SE"), ("Lookback Lens", "Lookback Lens"), ("EviGate plain", EG), ("EviGate", ER)]
for k, (t, name) in enumerate(TAGS):
    V = X[t]["verified_strict"]
    for j, (g, lab) in enumerate(VG):
        x = V["dia"]["metrics"][f"{g}@0.1"]
        out.append((f"\\multirow{{5}}{{*}}{{{name}}}" if j == 0 else "") + f" & {lab} & {V['msa']['metrics'][g]['aurc_all'][0]:.4f} & {pc(x['uar_src'])} & {pci(x['uar_tgt'])} & {ci(x['uar_diff'])} & {pc(x['gc_src'])} & {pc(x['gc_tgt'])} & {ci(x['gc_diff'])}\\\\")
    if k < 2: out.append("\\midrule")
w("VERIFIED", out)
for k in ["CONDG", "COST"]:
    open(f"{OUT}/tab_{k}.tex", "w").write(open(f"{OLD}/tab_{k}.tex").read())
print("tables written:", sorted(os.listdir(OUT)))
