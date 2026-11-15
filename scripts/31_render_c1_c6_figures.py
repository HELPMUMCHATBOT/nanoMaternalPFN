#!/usr/bin/env python3
"""Regenerate the eight publication figures from the checked-in measured C1-C6 CSVs.
Outputs are 300-DPI PNG, vector PDF and vector SVG; no new measurements.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"research/c1_c6_20261113"
OUT=DATA/"figures"
OUT.mkdir(parents=True,exist_ok=True)
plt.rcParams.update(dict(font_family="DejaVu Sans")) if False else None
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.titlesize":12,
"axes.labelsize":10,"svg.fonttype":"none","pdf.fonttype":42,
"axes.spines.top":False,"axes.spines.right":False,"savefig.dpi":300})
NAME={"adaptive_tiny_three":"Adaptive Tiny (3 experts)",
"adaptive_tiny_four":"Adaptive Tiny (4 experts)",
"adaptive_tiny":"Adaptive Tiny (2 experts)",
"adaptive_base_three":"Adaptive Base (3 experts)",
"adaptive_base_four":"Adaptive Base (4 experts)",
"adaptive_base":"Adaptive Base (2 experts)",
"tabpfn_v2_default":"TabPFN v2 Default",
"tabpfn_v2_single":"TabPFN v2 Single",
"distilled_tiny":"Distilled Tiny",
"logistic":"Logistic regression","lightgbm":"LightGBM"}
TASK={"uci_maternal_risk":"UCI maternal risk","vat_gdm":"VAT GDM",
"vat_delivery":"VAT delivery","low_birth_weight":"Low birth weight",
"cardiotocography":"Cardiotocography","pima_diabetes":"Pima diabetes",
"tpehg_preterm":"TPEHG preterm","ctu_cord_acidemia":"CTU cord acidemia"}
GREY="#88919B";BLUE="#225D87";TEAL="#287A72";ORANGE="#B45F38"
SPECS=[
("01_paired_auroc_effects","Paired source-cohort AUROC effects"),
("02_dataset_effects","Clinical task heterogeneity"),
("03_context_size_curves","Labeled-context performance"),
("04_latency_tradeoff","Inference-quality versus latency"),
("05_discrimination_calibration","Discrimination and calibration"),
("06_synthetic_budget_mixture","Training-budget and prior-mixture sweep"),
("07_robust_prior_matched","Matched synthetic prior ablation"),
("08_distillation_convergence","Student distillation learning curves")]

def csv(path):
    p=DATA/path
    if not p.is_file(): raise FileNotFoundError(p)
    return pd.read_csv(p)

def finish(fig,stem,footnote):
    fig.tight_layout(pad=1.7)
    if footnote:
        fig.text(.12,-.035,footnote,fontsize=8,va="top")
    for ext in ("png","pdf","svg"):
        fig.savefig(OUT/(stem+"."+ext),bbox_inches="tight",dpi=300,facecolor="white")
    plt.close(fig)

raw=csv("measured/real_data_all_draws.csv")
assert len(raw)==10736 and raw.method.nunique()==16,"Not the measured 10736-row 16-model benchmark"
bytask=raw.groupby(["dataset","method"],as_index=False)[["auroc","accuracy","brier","ece15","predict_ms"]].mean()
macro=bytask.groupby("method",as_index=False)[["auroc","accuracy","brier","ece15","predict_ms"]].mean()
bytask["source_cohort"]=bytask.dataset.map(lambda t:"vat" if t in ("vat_gdm","vat_delivery") else t)
bycohort=bytask.groupby(["source_cohort","method"],as_index=False)[["auroc","predict_ms"]].mean()
cohort=bycohort.groupby("method",as_index=False)[["auroc","predict_ms"]].mean()
paired=csv("tables/06_paired_cluster_bootstrap_and_signflip.csv")
tasks=csv("tables/07_auroc_dataset_differences.csv")
context=csv("tables/09_context_balanced_macro.csv")
probes=csv("tables/10_full_160_candidate_common_probe_ranking.csv")
distill=csv("tables/13_student_distillation_loss_history.csv")
assert len(probes)==160 and len(distill)==100,"Incomplete synthetic training or distillation"

# A. Seven-source-cohort paired forest (intervals are descriptive).
selected=["adaptive_tiny_three","adaptive_tiny_four","adaptive_base_three",
"adaptive_base_four","adaptive_tiny","adaptive_base","tabpfn_v2_single","distilled_tiny"]
df=paired.query('comparator=="tabpfn_v2_default" and metric=="auroc" and scope=="all"').set_index("model").loc[selected]
fig,ax=plt.subplots(figsize=(8.8,5.8));ys=np.arange(len(df))[::-1]
for i,(_,r) in enumerate(df.iterrows()):
    color=TEAL if i==0 else BLUE
    lo=r.ci95_cluster_bootstrap_low;hi=r.ci95_cluster_bootstrap_high
    mid=r.source_cohort_macro_difference
    ax.plot([lo,hi],[ys[i]]*2,lw=2,color=color)
    ax.plot([lo,lo],[ys[i]-.11,ys[i]+.11],color=color,lw=1)
    ax.plot([hi,hi],[ys[i]-.11,ys[i]+.11],color=color,lw=1)
    ax.scatter(mid,ys[i],s=44,color=color,zorder=4)
ax.axvline(0,ls="--",color=GREY,lw=1)
ax.set_yticks(ys,[NAME[k] for k in df.index]);ax.set_xlim(-.06,.056)
ax.set_title("A. Paired AUROC effects across seven source cohorts",loc="left",weight="bold")
ax.set_xlabel("Source-cohort paired AUROC difference vs TabPFN v2 Default")
ax.grid(axis="x",alpha=.2)
finish(fig,SPECS[0][0],"Whiskers: descriptive 95% cluster bootstrap over 7 source cohorts, not clinical-validation CIs.\nVAT GDM/delivery share a cohort; intervals crossing zero do not establish superiority.")

# B. Per-task signed effects.
col="adaptive_tiny_three minus tabpfn_v2_default"
df=tasks[["dataset",col]].rename(columns={col:"effect"}).sort_values("effect")
fig,ax=plt.subplots(figsize=(8.9,5.4));ys=np.arange(len(df))
for i,r in enumerate(df.itertuples(index=False)):
    color=TEAL if r.effect>=0 else ORANGE
    ax.plot([0,r.effect],[i,i],lw=2,color=color)
    ax.scatter(r.effect,i,s=42,color=color,zorder=3)
    ax.text(r.effect+(.003 if r.effect>0 else -.003),i,f"{r.effect:+.3f}",
            ha="left" if r.effect>=0 else "right",va="center",fontsize=8)
ax.axvline(0,ls="--",color=GREY)
ax.set_yticks(ys,[TASK[x] for x in df.dataset]);ax.set_xlim(-.069,.096)
ax.set_xlabel("AUROC difference (Adaptive Tiny 3 experts − TabPFN v2 Default)")
ax.set_title("B. Clinical task heterogeneity",loc="left",weight="bold")
ax.grid(axis="x",alpha=.2)
finish(fig,SPECS[1][0],"Each dot is a task-mean contrast, not a patient-level confidence interval.\nThe VAT endpoints come from the same source cohort.")

# C. Context-size scaling; disclose changing task coverage.
fig,ax=plt.subplots(figsize=(8.9,5.7))
for method,color in [("adaptive_tiny_three",TEAL),("tabpfn_v2_default",BLUE),
                     ("adaptive_tiny",ORANGE),("adaptive_base_three","#806BA2")]:
    d=context[context.method==method].sort_values("context")
    ax.plot(d.context,d.auroc,"o-",color=color,lw=1.7,ms=5,label=NAME[method])
ax.set_xscale("log",base=2);ax.set_xticks([16,32,64,128,256,512])
ax.xaxis.set_major_formatter(ScalarFormatter())
ax.axvspan(16,64,color=TEAL,alpha=.045);ax.axvline(80,ls=":",color=GREY,lw=1)
ax.set_xlabel("Labeled context records (log₂ scale)")
ax.set_ylabel("Macro AUROC for tasks available at each context size")
ax.set_title("C. Context-size response with coverage changes",loc="left",weight="bold")
ax.grid(alpha=.15);ax.legend(loc="upper left",fontsize=8,frameon=False)
counts=raw.groupby("context").dataset.nunique();bottom,top=ax.get_ylim()
for size,n in counts.items():
    ax.text(size,bottom+.015*(top-bottom),str(n)+" tasks",ha="center",fontsize=8)
finish(fig,SPECS[2][0],"Above 64 context records, fewer datasets contribute to the macro AUROC.\nDo not treat the right-hand region as a common-eight-task longitudinal curve.")

# D. Prediction latency trade-off. Explicitly plot every observation.
fig,ax=plt.subplots(figsize=(8.7,5.4))
ax.scatter(cohort.predict_ms,cohort.auroc,s=37,color=GREY,alpha=.67,zorder=3)
highlights=[
 ("adaptive_tiny_three",TEAL,(-112,17)),
 ("tabpfn_v2_default",BLUE,(-113,-24)),
 ("distilled_tiny",ORANGE,(-16,-24)),
 ("logistic","#7966A0",(9,7))]
for method,color,offset in highlights:
    r=cohort[cohort.method==method].iloc[0]
    ax.scatter(r.predict_ms,r.auroc,s=66,color=color,zorder=4)
    ax.annotate(NAME[method],(r.predict_ms,r.auroc),xytext=offset,
    textcoords="offset points",fontsize=8,arrowprops=dict(arrowstyle="-",lw=.6,color=color))
ax.set_xscale("log");ax.set_xlim(.27,340);ax.set_ylim(.606,.735)
ax.set_xlabel("Full held-out test-set prediction time on NVIDIA L4 (ms, log)")
ax.set_ylabel("Equal-source-cohort macro AUROC")
ax.set_title("D. Empirical performance–latency trade-off",loc="left",weight="bold")
ax.grid(alpha=.17)
finish(fig,SPECS[3][0],"All 16 methods shown. These are full test-set timings on L4,\nnot per-patient latency, mobile inference or device benchmarks.")

# E. Four-metric dot facets, never mix scale/direction.
methods=["adaptive_tiny_three","adaptive_tiny_four","adaptive_base_three",
         "tabpfn_v2_default","distilled_tiny"]
df=macro.set_index("method").loc[methods]
fig,axs=plt.subplots(1,4,figsize=(13.0,4.4),sharey=True)
yy=np.arange(len(methods))[::-1]
for k,(metric,label) in enumerate([("auroc","AUROC ↑"),("accuracy","Accuracy ↑"),
                                  ("brier","Brier ↓"),("ece15","ECE15 ↓")]):
    ax=axs[k];vals=df[metric].to_numpy()
    for j,value in enumerate(vals):
        color=TEAL if j==0 else BLUE if j==3 else GREY
        ax.scatter(value,yy[j],s=44,color=color)
        ax.plot([value,value],[yy[j]-.16,yy[j]+.16],lw=1.2,color=color)
    padding=max(float(np.ptp(vals))*.25,.004)
    ax.set_xlim(float(min(vals))-padding,float(max(vals))+padding)
    ax.set_title(label,fontsize=11);ax.grid(axis="x",alpha=.2)
    ax.tick_params(axis="x",labelsize=8,rotation=20)
    ax.tick_params(axis="y",length=0)
axs[0].set_yticks(yy,[NAME[m] for m in methods])
fig.suptitle("E. Ranking, accuracy and calibration: no universal winner",
             x=.04,ha="left",weight="bold",fontsize=12)
finish(fig,SPECS[4][0],"Eight-task macro means. Higher AUROC/accuracy is better; lower Brier/ECE15 is better.\nAggregate calibration scores are not patient-level calibration verification.")

# F. Synthetic budget × maternal-fraction learning response, SD bands.
fig,ax=plt.subplots(figsize=(8.8,5.8))
for i,(frac,dat) in enumerate(probes.groupby("maternal_fraction")):
    stat=dat.groupby("steps").mean_common_probe_loss.agg(["mean","std"]).sort_index()
    color=plt.get_cmap("tab10")(i);steps=stat.index.to_numpy()
    avg=stat["mean"].to_numpy();sd=stat["std"].to_numpy()
    ax.plot(steps,avg,"o-",lw=1.5,ms=4,color=color,label=f"{int(frac*100)}% maternal")
    ax.fill_between(steps,avg-sd,avg+sd,color=color,alpha=.08)
ax.set_xscale("log");ax.set_xticks([2500,5000,10000,25000])
ax.xaxis.set_major_formatter(ScalarFormatter())
ax.set_xlabel("Cumulative optimizer steps (log scale)")
ax.set_ylabel("Common synthetic-probe log loss (lower is better)")
ax.set_title("F. Pretraining budget × maternal task mixture",loc="left",weight="bold")
ax.grid(alpha=.16);ax.legend(ncol=3,fontsize=8,frameon=False)
finish(fig,SPECS[5][0],"Ribbons are ±1 SD across different configurations, not repeated random seeds,\nuncertainty about clinical performance or a causal effect estimate.")

# G. Paired robust-v3 vs v2 common-probe loss.
keys=["maternal_fraction","steps","encoder","normalization"]
d=probes.pivot(index=keys,columns="variant",values="mean_common_probe_loss").dropna()
assert len(d)==80,"Expected 80 matched synthetic prior comparisons"
fig,ax=plt.subplots(figsize=(8.2,5.4))
ax.scatter(d.v2,d.v3_robust,s=24,alpha=.65,color=BLUE)
lower=float(min(d.min()));upper=float(max(d.max()))
ax.plot([lower,upper],[lower,upper],ls="--",lw=1,color=GREY)
ax.set_xlabel("v2 prior common-probe log loss")
ax.set_ylabel("Robust-v3 prior common-probe log loss")
ax.set_title("G. Matched synthetic prior ablation (80 pairs)",loc="left",weight="bold")
ax.grid(alpha=.17)
finish(fig,SPECS[6][0],"Matched by mixture, optimizer steps, encoder and normalization. Above the diagonal\nmeans the robust-v3 prior has higher synthetic loss. One seed assignment only.")

# H. Distillation trajectory and model selection.
fig,ax=plt.subplots(figsize=(8.6,5.6))
ax.plot(distill.step,distill.loss,lw=1.5,color=BLUE,label="Held-out synthetic validation")
ax.plot(distill.step,distill.training_loss,lw=1.0,alpha=.7,color=GREY,label="Training")
best=distill.loc[distill.loss.idxmin()]
ax.scatter(best.step,best.loss,s=55,color=TEAL,zorder=4)
ax.annotate(f"Best checkpoint: {int(best.step):,} steps\nvalidation loss {best.loss:.4f}",
            (best.step,best.loss),xytext=(-130,25),textcoords="offset points",
            fontsize=8,arrowprops=dict(arrowstyle="-",lw=.7,color=TEAL))
ax.set_xlabel("Distillation optimizer step");ax.set_ylabel("Reported loss")
ax.set_title("H. Completed 25,000-step knowledge distillation",loc="left",weight="bold")
ax.grid(alpha=.17);ax.legend(frameon=False,fontsize=8)
finish(fig,SPECS[7][0],"Minimum held-out loss selected the saved checkpoint; full 25k steps confirms\ntraining completion, not clinical equivalence to the teacher ensemble.")

readme=[
"# nanoMaternalPFN C1–C6 | Publication-quality research figures","",
"These are the full 300-DPI Matplotlib plots, NOT the simplified hand-drawn SVG approximations.",
"GitHub embeds each high-resolution PNG for reliable display; vector PDF and SVG are linked.",
"All results are retrospective/exploratory and must not be interpreted as clinical superiority.",""]
for i,(stem,title) in enumerate(SPECS,1):
    readme.extend([f"## Figure {i}. {title}","",
     f"![{title}](./{stem}.png)","",
     f"[300-DPI PNG](./{stem}.png) | [Vector PDF](./{stem}.pdf) | [Editable SVG](./{stem}.svg)",""])
readme.extend(["## Provenance and caveats","",
"- 10,736 observed method/draw evaluations, 16 methods, 8 tasks and 7 source cohorts.",
"- Paired bootstrap intervals are descriptive across seven source cohorts, not confirmatory clinical intervals.",
"- Context-size coverage changes above 64; the population of tasks is not constant.",
"- Inference timings are measured full test-set predictions on L4, not single-patient/mobile latency.",
"- The so-called v3_selected_tiny checkpoint was selected from a v2 prior.",
"- Reproduce with: python scripts/31_render_c1_c6_figures.py",""])
(OUT/"README.md").write_text("\n".join(readme),encoding="utf-8")
print("Rendered all 8 figures in PNG, PDF and SVG; README uses PNG previews.")
