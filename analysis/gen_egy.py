import json
R={}
for t in ["Qwen7B","ALLaM7B","Qwen14B"]: R.update(json.load(open(f"egy_{t}.json")))
NAMES={"Qwen7B":"Qwen2.5-7B","ALLaM7B":"ALLaM-7B","Qwen14B":"Qwen2.5-14B"}
GATES=[("SC-Gen","SC-Gen"),("Semantic Entropy","SE"),("Lookback Lens","Lookback Lens"),("EviGate-TF","\\evg{}-TF"),("EviGate","\\evg{}"),("EviGate-R","\\evg{}-R"),("EviGate+LL","\\evg{} + Lookback Lens")]
s=lambda x: ("$-$" if x<0 else "$+$")+f"{abs(x):.1f}"
def ci(v): 
    p,lo,hi=[100*z for z in v]
    sg=lambda x,raw: ("$-$" if raw<0 else "$+$")+f"{abs(x):.1f}"
    return f"{sg(p,v[0])} [{sg(lo,v[1])}, {sg(hi,v[2])}]"
blocks=[]
for t,d in R.items():
    L=[]
    for j,(k,lab) in enumerate(GATES):
        a5=d["metrics"][f"{k}@0.05"]; a10=d["metrics"][f"{k}@0.1"]; au=d["aurc"][k]
        first=f"\\multirow{{{len(GATES)}}}{{*}}{{{NAMES[t]}}}" if j==0 else ""
        L.append(" & ".join([first,lab,f"{100*a5['uar_egy'][0]:.1f}",ci(a5['duar_egy']),f"{100*a5['gc_egy'][0]:.1f}",ci(a5['dgc_egy']),
                             f"{100*a10['uar_egy'][0]:.1f}",ci(a10['duar_egy']),f"{100*a10['gc_egy'][0]:.1f}",ci(a10['dgc_egy']),
                             f"{au['msa']:.4f}",f"{au['egy']:.4f}"])+"\\\\")
    blocks.append("\n".join(L))
open("tables_new/tab_EGY.tex","w").write("\n\\midrule\n".join(blocks)+"\n")
# stats for the text
main=["EviGate","EviGate-TF","Lookback Lens","SC-Gen","Semantic Entropy"]
for a in ["0.05","0.1"]:
    ub=[(100*R[t]["metrics"][f"{m}@{a}"]["duar_egy"][2],t,m) for t in R for m in main]
    sig=[(t,m) for t in R for m in main+["EviGate-R","EviGate+LL"] if R[t]["metrics"][f"{m}@{a}"]["duar_egy"][1]>0]
    print(a,"max ub main",max(ub),"sig increases",sig, "EviGate-R ub",[round(100*R[t]["metrics"][f"EviGate-R@{a}"]["duar_egy"][2],1) for t in R])
    print(a,"egy UAR range all gates", min(100*R[t]["metrics"][f"{m}@{a}"]["uar_egy"][0] for t in R for m in main), max(100*R[t]["metrics"][f"{m}@{a}"]["uar_egy"][0] for t in R for m in main))
for t,d in R.items():
    o=d["overlap"]
    print(t,"psi drop gulf",round(1-o["Q0"]["gulf"]/o["Q0"]["msa"],3),"egy",round(1-o["Q0"]["egy"]/o["Q0"]["msa"],3),"psir egy",round(1-o["Q2"]["egy"]/o["Q2"]["msa"],3),
          "| EviGate dGC05 egy",[round(100*x,1) for x in d["metrics"]["EviGate@0.05"]["dgc_egy"]],"gulf",[round(100*x,1) for x in d["metrics"]["EviGate@0.05"]["dgc_gulf"]],
          "R",[round(100*x,1) for x in d["metrics"]["EviGate-R@0.05"]["dgc_egy"]], "LL",[round(100*x,1) for x in d["metrics"]["Lookback Lens@0.05"]["dgc_egy"]],
          "backbone", d["backbone"])
