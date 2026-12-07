#!/usr/bin/env python3
"""Reproducible aggregate-only statistics and journal figures for nanoMaternalPFN.

Input: nmpfn_verified_metrics_review.zip (verified SageMaker, no patient rows).
Output: researcher-review figures, summaries, and provenance. Repeated context
     draws are NOT independent patients/cohorts. Cohort-group averages treat VAT
     diabetes and delivery tasks as sharing one source cohort.
"""
from __future__ import annotations
import argparse, hashlib, itertools, json, math, os, textwrap, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, LogLocator, ScalarFormatter

PHASES=('E2','E3','E4','E5','E6','E7','E8','E10','E11')
PRED=('E2','E3','E5','E6','E7','E8','E11')
PRIMARY='metrics_auroc'
COHORTS=['cardiotocography','ctu_cord_acidemia','low_birth_weight','physionet_vat','pima_diabetes','tpehg_preterm','uci_maternal_risk']
METHOD_COLORS={
    'tiny_mixture':'#087e8b','tiny_generic':'#006ea6','tabpfn_v2_default':'#aa3b39',
    'logistic':'#657991','random_forest':'#b88c44','xgboost':'#8560a7','lightgbm':'#d06a48',
    'adaptive_tiny_2expert':'#8c9e52','adaptive_tiny_3expert':'#5b6a92',
    'E11_step5000':'#61758d','E11_step10000':'#087e8b','E11_step20000':'#b94b47',
    'context_cv_softmax':'#087e8b',
}
NAVY='#1e3448'; TEAL='#087e8b'; ORANGE='#dd7846'; RED='#b94b47'; INK='#203343'; SLATE='#6e7b88'
TASK_NAMES={'uci_maternal_risk':'Maternal Risk','vat_gdm':'VAT Gestational Diabetes',
  'vat_delivery':'VAT Delivery','low_birth_weight':'Low Birth Weight','cardiotocography':'Cardiotocography',
  'pima_diabetes':'Pima Diabetes','tpehg_preterm':'TPEHG Preterm','ctu_cord_acidemia':'CTU Cord Acidemia'}


def read_data(source):
    with zipfile.ZipFile(source) as z:
        if z.testzip() is not None:raise RuntimeError('Corrupted ZIP CRC')
        names=z.namelist()
        if len(names)!=len(set(names)):raise RuntimeError('Duplicate ZIP entry names')
        if any(n.startswith('/') or '..' in Path(n).parts for n in names):raise RuntimeError('Unsafe ZIP entry name')
        manifest=json.loads(z.read('REVIEW_BUNDLE_MANIFEST.json'))
        for name,sha in manifest['entry_sha256'].items():
            if hashlib.sha256(z.read(name)).hexdigest()!=sha:raise RuntimeError('Manifest hash mismatch: '+name)
        assert manifest['research_job']=='nmpfn-eval-20261116-164544'
        assert manifest['research_input_fingerprint']=='5fbccbefb2861a6c347f0898a2ae7cd074088820dabc46d745901d0fb6e3cba2'
        summary=json.loads(z.read('audit/VERIFIED_EVIDENCE_SUMMARY.json'))
        assert all(summary['observed_evidence_status'][p]['status']=='measured_verified' for p in PHASES)
        df={p:pd.json_normalize(json.loads(z.read(f'metrics/{p}_draws.json')),sep='_') for p in PRED}
        cpu=pd.DataFrame(json.loads(z.read('metrics/E4_matched_cpu_profiles.json')))
        e10=pd.json_normalize(json.loads(z.read('metrics/E10_quantized_draws.json')),sep='_')
        p5=pd.json_normalize(json.loads(z.read('metrics/E5_aggregate_paired_patient_comparisons.json')),sep='_')
        for p in PRED:
            if len(df[p])!=manifest['phase_counts'][p]: raise RuntimeError(f'Count mismatch in {p}')
            if df[p].duplicated(['dataset','context','draw_seed','method','condition']).any():
                raise RuntimeError('Duplicated draw key in '+p)
            if not df[p]['source_cohort'].isin(COHORTS).all():raise RuntimeError('Unknown source cohort in '+p)
        if len(e10)!=manifest['phase_counts']['E10'] or len(cpu)!=manifest['phase_counts']['E4_method_profiles'] or len(p5)!=manifest['phase_counts']['E5_patient_comparisons']:
            raise RuntimeError('E4/E10/E5 count mismatch')
        assert not cpu.duplicated(['dataset','context','method']).any()
        assert not e10.duplicated(['dataset','context','seed']).any()
        return df,cpu,e10,p5,manifest,summary


def summarize_cohort_frame(frame, value='delta'):
    # Each task gets equal weight within its source cohort, and each source cohort
    # gets equal weight across the study. No draw-level independence is assumed.
    tasks=frame.groupby(['source_cohort','dataset'],as_index=False)[value].mean()
    co=tasks.groupby('source_cohort',as_index=False)[value].mean()
    return tasks,co


def cohort_inference(values,label='default',nboot=20000):
    values=np.asarray(values,dtype=float)
    values=values[np.isfinite(values)]
    if len(values)<3:raise ValueError('Too few cohorts to estimate uncertainty')
    seed=int(hashlib.sha256(label.encode()).hexdigest()[:12],16)%(2**32)
    rng=np.random.default_rng(seed)
    ix=rng.integers(0,len(values),(nboot,len(values)))
    boot=values[ix].mean(axis=1)
    # Coarse seven-source percentile interval is exploratory, not a patient-level CI.
    lo,hi=np.quantile(boot,[.025,.975]); mean=values.mean()
    combos=np.asarray(list(itertools.product([-1.,1.],repeat=len(values))))
    null=np.abs((combos*values).mean(axis=1))
    p=float(np.mean(null >= abs(mean)-1e-14))
    return {'effect':float(mean),'ci_low':float(lo),'ci_high':float(hi),
            'p_signflip_two_sided':p,'n_source_cohorts':len(values),
            'nboot':nboot,'n_positive_cohorts':int((values>0).sum()),
            'n_negative_cohorts':int((values<0).sum())}


def paired_frame(df,method_a,method_b,metric=PRIMARY,condition='clean'):
    key=['dataset','source_cohort','context','draw_seed','condition']
    a=df[(df.method==method_a)&(df.condition==condition)][key+[metric]].rename(columns={metric:'a'})
    b=df[(df.method==method_b)&(df.condition==condition)][key+[metric]].rename(columns={metric:'b'})
    if len(a)==0 or len(b)==0:raise RuntimeError('No measured draws for contrast')
    out=a.merge(b,on=key,validate='one_to_one',how='inner')
    if len(out)!=len(a) or len(out)!=len(b):raise RuntimeError('Nonmatching paired draw design')
    out['delta']=out['a']-out['b']
    # AUROC/accuracy high = favorable; Brier/ECE low = favorable.
    if metric in ('metrics_brier','metrics_ece15'):out['delta']*=-1
    return out


def prep_contrasts(dfs):
    defs=[
        ('E2','E2_postln','E2_reference'),
        ('E2','E2_no_class_aug','E2_reference'),
        ('E2','E2_no_sign_aug','E2_reference'),
        ('E2','E2_no_missing_indicator','E2_reference'),
        ('E2','E2_cosine','E2_reference'),
        ('E5','tiny_generic','tabpfn_v2_default'),
        ('E5','tiny_mixture','tabpfn_v2_default'),
        ('E6','context_cv_softmax','uniform'),
        ('E6','context_cv_softmax','context_cv_winner'),
        ('E6','context_cv_softmax','fixed_v2_mixture'),
        ('E7','E7_maternal_000','E7_maternal_070_reference'),
        ('E7','E7_maternal_025','E7_maternal_070_reference'),
        ('E7','E7_maternal_050','E7_maternal_070_reference'),
        ('E7','E7_maternal_100','E7_maternal_070_reference'),
        ('E11','E11_step10000','E11_step5000'),
        ('E11','E11_step20000','E11_step5000'),
    ]
    out=[];cohort_rows=[];tasks=[]
    for phase,a,b in defs:
        for metric in ('metrics_auroc','metrics_accuracy','metrics_brier','metrics_ece15'):
            pair=paired_frame(dfs[phase],a,b,metric)
            t,co=summarize_cohort_frame(pair)
            stat=cohort_inference(co.delta,f'{phase}:{a}:{b}:{metric}')
            out.append({'phase':phase,'model_a':a,'model_b':b,'metric':metric.replace('metrics_',''),
                 'direction':'positive favors model_a', 'n_paired_draws':len(pair),
                 'n_tasks':len(t),**stat})
            cohort_rows += [{'phase':phase,'model_a':a,'model_b':b,'metric':metric.replace('metrics_',''),
                             'cohort':r.source_cohort,'delta':float(r.delta)} for r in co.itertuples(index=False)]
            tasks += [{'phase':phase,'model_a':a,'model_b':b,'metric':metric.replace('metrics_',''),
                       'cohort':r.source_cohort,'dataset':r.dataset,'delta':float(r.delta)} for r in t.itertuples(index=False)]
    contrasts=pd.DataFrame(out)
    # Holm family-wise correction across *all 16 exploratory AUROC model contrasts*.
    au=contrasts.metric=='auroc'
    p=contrasts.loc[au,'p_signflip_two_sided'].values
    ordering=np.argsort(p);adjusted=np.empty(len(p));running=0.
    for rank,ix in enumerate(ordering):
        running=max(running,float((len(p)-rank)*p[ix]))
        adjusted[ix]=min(1.,running)
    contrasts.loc[au,'p_holm_16_auroc_contrasts']=adjusted
    return contrasts,pd.DataFrame(cohort_rows),pd.DataFrame(tasks)


def prep_e8(dfs):
    df=dfs['E8'];keys=['dataset','source_cohort','context','draw_seed','method']
    clean=df[df.condition=='clean'][keys+['metrics_auroc','metrics_brier','metrics_ece15']]
    rows=[];cr=[]
    for cond in ('missing_0.10','missing_0.25','noise_0.10','noise_0.25','imbalance_minority_0.50'):
        case=df[df.condition==cond][keys+['metrics_auroc','metrics_brier','metrics_ece15']]
        pair=case.merge(clean,on=keys,how='inner',validate='one_to_one',suffixes=('_stress','_clean'))
        if len(pair)!=len(case):raise RuntimeError('E8 missing clean controls')
        for method,part in pair.groupby('method'):
            for met in ('auroc','brier','ece15'):
                part=part.copy();v=f'metrics_{met}'
                part['delta']=part[v+'_stress']-part[v+'_clean']
                if met in ('brier','ece15'):part['delta']*=-1
                t,c=summarize_cohort_frame(part)
                r=cohort_inference(c.delta,f'E8:{cond}:{method}:{met}')
                rows.append({'condition':cond,'method':method,'metric':met,'n_paired_draws':len(part),
                             'n_tasks':len(t),**r})
                cr.extend([{'condition':cond,'method':method,'metric':met,'cohort':c0.source_cohort,'delta':float(c0.delta)} for c0 in c.itertuples(index=False)])
    return pd.DataFrame(rows),pd.DataFrame(cr)


def prep_q(q):
    # Pair within task/context/seed, then average within task, then source cohort.
    q=q.copy()
    q['source_cohort']=q.dataset.map(lambda x:'physionet_vat' if x.startswith('vat_') else x)
    q['auroc_delta']=q['int8_auroc']-q['fp32_auroc']
    q['brier_benefit']=q['fp32_brier']-q['int8_brier']
    q['log_latency_ratio']=np.log(q.int8_timing_p50_ms/q.fp32_timing_p50_ms)
    q['log_p99_ratio']=np.log(q.int8_timing_p99_ms/q.fp32_timing_p99_ms)
    q['size_reduction_fraction']=1-q.int8_graph_size_mb/q.fp32_graph_size_mb
    q['latency_ratio']=np.exp(q.log_latency_ratio)
    stats={}
    for name in ('auroc_delta','brier_benefit','log_latency_ratio','log_p99_ratio'):
        _,co=summarize_cohort_frame(q.rename(columns={name:'delta'}))
        stats[name]=cohort_inference(co.delta,'E10:'+name)
    # Graph size is one per unique dataset/context, not 671 independent exports.
    graphs=q[['dataset','context','fp32_graph_size_mb','int8_graph_size_mb','size_reduction_fraction']].drop_duplicates()
    if len(graphs)!=34:raise RuntimeError('Expected 34 distinct E10 graph pairs')
    return q,graphs,stats


def prep_cpu(cpu):
    cpu=cpu.copy()
    cpu['source_cohort']=cpu.dataset.map(lambda x:'physionet_vat' if x.startswith('vat_') else x)
    wide=cpu.pivot(index=['dataset','source_cohort','context'],columns='method',values='query_p50_ms')
    wide=wide.reset_index()
    wide['tabpfn_over_tiny']=wide.tabpfn_v2_default/wide.tiny_mixture
    wide['log_tabpfn_over_tiny']=np.log(wide.tabpfn_over_tiny)
    _,co=summarize_cohort_frame(wide.rename(columns={'log_tabpfn_over_tiny':'delta'}))
    stats=cohort_inference(co.delta,'E4:tabpfn/tiny')
    return cpu,wide,stats


def style():
    plt.rcParams.update({
      'figure.facecolor':'white','axes.facecolor':'white',
      'savefig.facecolor':'white','font.family':'DejaVu Sans',
      'font.size':10.0,'axes.titlesize':12,'axes.labelsize':10,
      'axes.titleweight':'bold','axes.labelcolor':INK,'text.color':INK,
      'xtick.color':'#4e5d69','ytick.color':'#4e5d69',
      'axes.spines.top':False,'axes.spines.right':False,
      'axes.edgecolor':'#b1b9c1','axes.linewidth':.7,
      'grid.color':'#dde5e9','grid.alpha':.72,'grid.linewidth':.65,
      'legend.fontsize':8.5,'figure.dpi':130,
      'savefig.dpi':260,'svg.fonttype':'none'})


def finish(fig,out,stem,footnote):
    # Reserve a true bottom strip for the note. Without this, tight bounding
    # boxes can overlay captions on x-axis labels in the exported PNG/SVG.
    fig.tight_layout(rect=[0,.13,1,.95],pad=1.1)
    fig.text(.025,.02,footnote,fontsize=7.5,color='#53616c',ha='left',va='bottom')
    fig.savefig(out/'figures'/f'{stem}.png',bbox_inches='tight',pad_inches=.20,dpi=260)
    fig.savefig(out/'figures'/f'{stem}.svg',bbox_inches='tight',pad_inches=.20)
    plt.close(fig)


def forest(data,phase,label_map,out,stem,title,xlabel='Paired difference in AUROC',color=TEAL,limits=None):
    part=data[(data.phase==phase)&(data.metric=='auroc')].copy()
    # preserve ordering by label_map insertion
    keys=list(label_map)
    part=part.set_index('model_b' if phase=='E6' else 'model_a').loc[keys].reset_index()
    fig,ax=plt.subplots(figsize=(9.3,max(3.4,1.05*len(part)+1.5)))
    ys=np.arange(len(part))[::-1]
    ax.axvline(0,color=INK,lw=1.15,ls='--')
    for y,r in zip(ys,part.itertuples(index=False)):
        ax.plot([r.ci_low,r.ci_high],[y,y],lw=2.6,color=color,alpha=.8,solid_capstyle='round',zorder=3)
        ax.plot([r.ci_low,r.ci_low],[y-.075,y+.075],color=color,lw=1.3)
        ax.plot([r.ci_high,r.ci_high],[y-.075,y+.075],color=color,lw=1.3)
        ax.scatter(r.effect,y,s=65,color=color,edgecolors='white',linewidths=1,zorder=5)
        ax.annotate(f'{r.effect:+.3f}  [{r.ci_low:+.3f}, {r.ci_high:+.3f}]',
                    xy=(max(part.ci_high.max(),0)+.014,y),ha='left',va='center',fontsize=9,color=INK)
    ax.set_yticks(ys,list(label_map.values()))
    ax.set_title(title,pad=18,loc='left')
    ax.set_xlabel(xlabel+'  (positive favors first-named model)')
    ax.set_ylim(-.55,len(part)-.45)
    right=max(part.ci_high.max(),0)+.12
    left=min(part.ci_low.min(),0)-.02
    ax.set_xlim(left,right)
    ax.grid(axis='x')
    finish(fig,out,stem,'Equal-weight source-cohort means (7); 95% source-cluster bootstrap intervals; exploratory, not patient-level inference.')


def plot_e5(contrasts,df,out):
    forest(contrasts,'E5',{'tiny_generic':'Tiny generic vs TabPFN v2','tiny_mixture':'Tiny mixture vs TabPFN v2'},
           out,'P1_F01_clinical_transfer_forest',
           'Paper 1 · Retrospective clinical transfer: paired AUROC differences')
    # Task-level paired performance: 8 tasks, not 8 independent recruited cohorts.
    d=df['E5'].groupby(['dataset','method'],as_index=False)['metrics_auroc'].mean()
    fig,ax=plt.subplots(figsize=(9.5,5.8))
    colors={'tiny_generic':METHOD_COLORS['tiny_generic'], 'tiny_mixture':METHOD_COLORS['tiny_mixture']}
    methods=['tiny_generic','tiny_mixture','tabpfn_v2_default']
    x=np.arange(len(TASK_NAMES));offsets=[-.19,0,.19]
    for meth,off in zip(methods,offsets):
        part=d[d.method==meth].set_index('dataset')
        ax.scatter(x+off,[part.loc[t,'metrics_auroc'] for t in TASK_NAMES],s=58,
                   color=METHOD_COLORS[meth],label=meth.replace('_',' '),alpha=.9)
    for k,t in enumerate(TASK_NAMES):
        values=d[d.dataset==t].set_index('method').metrics_auroc
        ax.plot([k-.19,k+.19],[values['tiny_generic'],values['tabpfn_v2_default']],
                color='#c1c9ce',lw=1,zorder=0)
    ax.set_xticks(x,[TASK_NAMES[t] for t in TASK_NAMES],rotation=30,ha='right')
    ax.set_ylabel('Mean AUROC across matched context draws')
    ax.set_ylim(.42,1.01)
    ax.set_title('Paper 1 · Task-level differences matter more than pooled draws',loc='left',pad=16)
    ax.grid(axis='y');ax.legend(ncol=3,frameon=False,loc='upper right',bbox_to_anchor=(.995,.985),fontsize=8.5)
    finish(fig,out,'P1_F02_task_level_paired_auroc',
           'Repeated context draws reuse fixed held-out patients; VAT outcomes share one source cohort. No independent validation claimed.')


def plot_e2(contrasts,out):
    forest(contrasts,'E2',{
     'E2_postln':'Post-LN vs reference','E2_no_class_aug':'No class augmentation vs reference',
     'E2_no_sign_aug':'No sign augmentation vs reference',
     'E2_no_missing_indicator':'No missingness indicator vs reference',
     'E2_cosine':'Cosine schedule vs reference'},out,'P1_F03_training_arm_forest',
     'Paper 1 · Controlled training-arm comparisons (AUROC)')


def plot_e7(df,out):
    f=df['E7'].copy()
    map_fraction={'E7_maternal_000':0.,'E7_maternal_025':.25,'E7_maternal_050':.50,
                  'E7_maternal_070_reference':.70,'E7_maternal_100':1.}
    f['fraction']=f.method.map(map_fraction)
    tasks=f.groupby(['source_cohort','dataset','fraction'],as_index=False).metrics_auroc.mean()
    cohorts=tasks.groupby(['source_cohort','fraction'],as_index=False).metrics_auroc.mean()
    avg=cohorts.groupby('fraction').metrics_auroc.agg(['mean','std','count']).reset_index()
    fig,ax=plt.subplots(figsize=(8.8,5.5))
    for cohort,g in cohorts.groupby('source_cohort'):
        ax.plot(g.fraction*100,g.metrics_auroc,'o-',color='#abb9c3',lw=1.15,ms=3.8,alpha=.65)
    ax.plot(avg.fraction*100,avg['mean'],'o-',color=NAVY,lw=3,ms=8,zorder=6,label='Cohort-equal mean (n=7)')
    ax.axvline(70,color=ORANGE,ls=':',lw=1.7,alpha=.9)
    ax.set_xticks([0,25,50,70,100],['0%','25%','50%','70%','100%'])
    ax.set_xlabel('Maternal-prior fraction in synthetic training mixture')
    ax.set_ylabel('AUROC (cohort-equal mean of task/draw means)')
    ax.set_title('Paper 1 · Maternal-prior mixing is non-monotonic',loc='left',pad=14)
    ax.grid(axis='y');ax.legend(frameon=False,loc='best')
    finish(fig,out,'P1_F04_maternal_fraction_response',
           'Light lines: each of 7 source cohorts. 70% is the original reference; differences are retrospective, exploratory.')


def plot_e6(contrasts,out):
    forest(contrasts,'E6',{'uniform':'CV softmax vs uniform',
           'context_cv_winner':'CV softmax vs CV winner',
           'fixed_v2_mixture':'CV softmax vs fixed v2 mixture'},out,
           'P1_F05_expert_routing_forest','Paper 1 · Context-based expert routing: paired comparisons')


def plot_e11(df,out):
    f=df['E11'];task=f.groupby(['source_cohort','dataset','context','method'],as_index=False).metrics_auroc.mean()
    coh=task.groupby(['source_cohort','context','method'],as_index=False).metrics_auroc.mean()
    fig,ax=plt.subplots(figsize=(9.2,5.4))
    for method in ('E11_step5000','E11_step10000','E11_step20000'):
        dd=coh[coh.method==method]
        gg=dd.groupby('context').metrics_auroc.agg(['mean','count']).reset_index()
        xs=gg.context.values
        ys=gg['mean'].values
        ax.plot(xs,ys,'o-',lw=2.5,ms=6,color=METHOD_COLORS[method],label=method.replace('E11_step','')+' steps')
        bands=[]
        for ctx in xs:
            v=dd[dd.context==ctx].metrics_auroc.to_numpy()
            if len(v)>=3:
                b=cohort_inference(v,f'E11:{method}:{ctx}',6000)
                bands.append((b['ci_low'],b['ci_high']))
            else: bands.append((float('nan'),float('nan')))
        ax.fill_between(xs,[x[0] for x in bands],[x[1] for x in bands],
                        color=METHOD_COLORS[method],alpha=.10,linewidth=0)
    ax.set_xscale('log',base=2);ax.set_xticks([16,32,64,128,256,512],[16,32,64,128,256,512])
    ax.set_xlabel('Context size (log₂ spacing)');ax.set_ylabel('Source-cohort-equal mean AUROC')
    ax.set_title('Paper 1 · Training-step budgets versus test-context size',loc='left',pad=16)
    ax.grid(axis='both');ax.legend(frameon=False,ncol=3,loc='best')
    finish(fig,out,'P1_F06_training_steps_context_curves',
          'Shading: exploratory source-cohort bootstrap; held-out patients are reused across contexts and budgets.')


def plot_e8(stress,out):
    f=stress[stress.metric=='auroc'];conds=['missing_0.10','missing_0.25','noise_0.10','noise_0.25','imbalance_minority_0.50']
    names=['10% missing','25% missing','Noise σ=0.10×SD','Noise σ=0.25×SD','50% minority retained']
    fig,ax=plt.subplots(figsize=(9.8,6.2));ax.axhline(0,lw=1,color=INK,ls='--')
    for j,method in enumerate(['tiny_generic','tiny_mixture','tabpfn_v2_default']):
        part=f[f.method==method].set_index('condition').loc[conds]
        xx=np.arange(len(conds))+(j-1)*.16
        ax.errorbar(xx,part.effect,yerr=[part.effect-part.ci_low,part.ci_high-part.effect],
                    fmt='o',ms=6,capsize=3,lw=1.8,elinewidth=1.6,
                    color=METHOD_COLORS[method],label=method.replace('_',' '))
    ax.set_xticks(np.arange(len(conds)),names,rotation=17,ha='right')
    ax.set_ylabel('AUROC change relative to clean (same task/context/draw)')
    ax.set_title('Paper 1 · Retrospective robustness: matched stress effects',loc='left',pad=15)
    ax.set_ylim(-.043,.017)
    ax.grid(axis='y');ax.legend(frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.5,.995),fontsize=8.5)
    finish(fig,out,'P1_F07_robustness_stress_forest',
          'AUROC change favors positive; 95% cluster intervals across 7 source cohorts; stress variants are simulations, not new cohorts.')


def plot_cpu(cpu,wide,cstats,out):
    subset=['logistic','xgboost','random_forest','tiny_generic','tiny_mixture',
            'adaptive_tiny_2expert','adaptive_tiny_3expert','tabpfn_v2_default']
    fig,ax=plt.subplots(figsize=(9.3,6.0))
    for method in subset:
        x=np.sort(cpu[cpu.method==method].query_p50_ms.values)
        ecdf=np.arange(1,len(x)+1)/len(x)
        ax.step(x,ecdf,where='post',lw=2.1,color=METHOD_COLORS[method],label=method.replace('_',' '))
    ax.set_xscale('log')
    ax.set_xlabel('CPU single-query p50 latency per task/context profile (ms; log scale)')
    ax.set_ylabel('Empirical fraction of the 34 matched configurations')
    ax.set_title('Paper 2 · CPU latency distributions for matched benchmarks',loc='left',pad=17)
    ax.grid(axis='both');ax.legend(frameon=False,fontsize=8,loc='center left',bbox_to_anchor=(1.00,.5))
    finish(fig,out,'P2_F01_cpu_latency_ecdf',
          'SageMaker x86 CPU, 34 matched task/context configurations, one query per call; not native ARM or mobile energy.')

    fig,ax=plt.subplots(figsize=(8.3,6.0))
    x=wide.tabpfn_v2_default.values;y=wide.tiny_mixture.values
    c=wide.context.values
    cmap='viridis'
    sc=ax.scatter(x,y,c=np.log2(c),cmap=cmap,s=43,alpha=.85,edgecolors='white',lw=.5)
    ax.plot([.1,10000],[.1,10000],'--',lw=1.1,color='#8b989f',label='Parity')
    ax.set_xscale('log');ax.set_yscale('log');ax.set_xlim(min(x)*.75,max(x)*1.4);ax.set_ylim(min(y)*.55,max(y)*2.6)
    ax.set_xlabel('TabPFN v2, matched CPU p50 (ms)');ax.set_ylabel('Tiny mixture, matched CPU p50 (ms)')
    ax.set_title('Paper 2 · Per-configuration CPU speed: nanoMaternalPFN vs TabPFN v2',loc='left',pad=16)
    cb=fig.colorbar(sc,ax=ax,fraction=.05,pad=.04);cb.set_label('log₂ context size');cb.set_ticks(np.log2([16,32,64,128,256,512]),labels=[16,32,64,128,256,512])
    ax.grid(axis='both')
    ax.text(.02,.98,f'Median matched ratio: {np.median(x/y):.1f}×',transform=ax.transAxes,va='top',fontsize=11,color=NAVY)
    finish(fig,out,'P2_F02_cpu_paired_latency_scatter',
          '34 paired task/context profiles, isolated x86 CPU processes; the figure does NOT establish Android throughput.')

    fig,ax=plt.subplots(figsize=(9.1,6.0))
    for method in ['logistic','random_forest','xgboost','lightgbm','tiny_generic',
                   'tiny_mixture','adaptive_tiny_2expert','adaptive_tiny_3expert','tabpfn_v2_default']:
        frame=cpu[cpu.method==method]
        ax.scatter(frame.query_p50_ms,frame.observed_rss_increment_mb,s=14,alpha=.20,
                   color=METHOD_COLORS.get(method,'#9c9ea5'),rasterized=True)
        x=float(frame.query_p50_ms.median());y=float(frame.observed_rss_increment_mb.median())
        ax.scatter([x],[y],marker='D',s=50,color=METHOD_COLORS.get(method,'#9c9ea5'),edgecolors='white',lw=.8,zorder=6,
                   label=method.replace('_',' '))
    ax.legend(frameon=False,fontsize=8,loc='center left',bbox_to_anchor=(1.0,.5))
    ax.set_xscale('log')
    ax.set_xlabel('Median single-query p50 latency, milliseconds (log axis)')
    ax.set_ylabel('Observed process RSS increase, MB')
    ax.set_title('Paper 2 · CPU latency–memory trade-off',loc='left',pad=15)
    ax.grid(axis='both')
    finish(fig,out,'P2_F03_cpu_latency_rss_tradeoff',
          'Diamonds are per-method medians across 34 configurations; faint dots are individual profiles. RSS snapshots ≠ peak allocator high-water.')


def plot_e10(q,graphs,qstats,out):
    fig,ax=plt.subplots(figsize=(8.6,6.0))
    x=q.fp32_timing_p50_ms;y=q.int8_timing_p50_ms
    sc=ax.scatter(x,y,c=np.log2(q.context),cmap='viridis',s=14,alpha=.30,rasterized=True)
    z=np.array([min(min(x),min(y)),max(max(x),max(y))])
    ax.plot(z,z,'--',color='#2d4d5b',lw=1.3,label='Parity')
    ax.set_xscale('log');ax.set_yscale('log')
    ax.set_xlabel('FP32 ONNX p50 inference, ms (log scale)')
    ax.set_ylabel('INT8 ONNX p50 inference, ms (log scale)')
    ax.set_title('Paper 2 · Quantization speed depends on context length',loc='left',pad=16)
    ax.grid(axis='both')
    cb=fig.colorbar(sc,ax=ax,pad=.03,fraction=.05);cb.set_label('Context size');cb.set_ticks(np.log2([16,32,64,128,256,512]),labels=[16,32,64,128,256,512])
    finish(fig,out,'P2_F04_int8_fp32_paired_latency',
          '671 paired context draws on ONNX CPU; same held-out patients recur. Above parity = INT8 slower; below parity = INT8 faster.')

    fig,ax=plt.subplots(figsize=(9.2,5.8))
    # cohort-based geometric mean of paired latency ratios for each context
    rows=[]
    for ctx,g in q.groupby('context'):
        _,c=summarize_cohort_frame(g.rename(columns={'log_latency_ratio':'delta'}))
        if len(c)>=3:
            stat=cohort_inference(c.delta,'quant-context:'+str(ctx))
            centre,lo,hi=np.exp(stat['effect']),np.exp(stat['ci_low']),np.exp(stat['ci_high'])
        else:
            centre,lo,hi=np.exp(c.delta.mean()),float('nan'),float('nan')
        rows.append({'context':ctx,'ratio':centre,'lo':lo,'hi':hi,
                     'faster_fraction':float((g.latency_ratio<1).mean()),'n':len(g),'ncohort':len(c)})
    cdf=pd.DataFrame(rows).sort_values('context')
    ax.axhline(1,color=INK,ls='--',lw=1.2)
    ax.plot(cdf.context,cdf.ratio,'o-',lw=2.3,ms=8,color=TEAL)
    eligible=cdf[cdf.ncohort>=3]
    ax.errorbar(eligible.context,eligible.ratio,
                yerr=[eligible.ratio-eligible.lo,eligible.hi-eligible.ratio],fmt='none',capsize=4,
                color=TEAL,ecolor=TEAL,lw=1.7)
    ax.set_xscale('log',base=2)
    ax.set_xticks([16,32,64,128,256,512],[16,32,64,128,256,512])
    ax.set_xlabel('Context size (log₂ spacing)')
    ax.set_ylabel('Geometric mean latency ratio: INT8 / FP32')
    ax.set_title('Paper 2 · INT8 crossover: slower at small contexts, faster at large',loc='left',pad=15)
    ax.grid(axis='both')
    finish(fig,out,'P2_F05_int8_context_latency_crossover',
          'Ratios average within task then source cohort; 95% cohort bootstrap where >=3 cohorts; context 512 has n=2, no CI.')

    # One dot per truly distinct exported graph (dataset/context), AUROC is averaged across seeds.
    gdf=q.groupby(['dataset','context'],as_index=False).auroc_delta.mean().merge(graphs,on=['dataset','context'],validate='one_to_one')
    fig,ax=plt.subplots(figsize=(9.0,5.8))
    sc=ax.scatter(gdf.size_reduction_fraction*100,gdf.auroc_delta*100,c=np.log2(gdf.context),cmap='viridis',
                  s=70,alpha=.88,edgecolors='white',lw=.8)
    ax.axhline(0,ls='--',lw=1.1,color=INK)
    ax.set_xlabel('ONNX graph file size reduction (%)')
    ax.set_ylabel('INT8 − FP32 AUROC (percentage points)')
    ax.set_title('Paper 2 · Model compression versus discrimination change',loc='left',pad=16)
    ax.grid(axis='both')
    cb=fig.colorbar(sc,ax=ax,pad=.03,fraction=.05);cb.set_label('Context size');cb.set_ticks(np.log2([16,32,64,128,256,512]),labels=[16,32,64,128,256,512])
    finish(fig,out,'P2_F06_compression_accuracy_scatter',
          'Each point = one of 34 unique dataset/context ONNX graph pairs; AUROC difference averaged over matched draws.')
    return cdf


def record_csv(df,loc):
    df.to_csv(loc,index=False,float_format='%.10g')


def make_report(out,zip_path,manifest,contrast,stress,cpu,cwide,cstats,q,graphs,qstats,e5,cdf):
    cs=contrast[(contrast.metric=='auroc')].copy()
    def get(p,a,b):
        row=cs[(cs.phase==p)&(cs.model_a==a)&(cs.model_b==b)].iloc[0]
        return row
    def fci(row,mult=100):return f"{row['effect']*mult:+.2f} pp [95% cluster interval {row['ci_low']*mult:+.2f}, {row['ci_high']*mult:+.2f}; exact sign-flip p={row['p_signflip_two_sided']:.4f}; Holm-adjusted p={row['p_holm_16_auroc_contrasts']:.4f}]"
    rq=get('E5','tiny_mixture','tabpfn_v2_default')
    rg=get('E5','tiny_generic','tabpfn_v2_default')
    r70=get('E7','E7_maternal_000','E7_maternal_070_reference')
    r100=get('E7','E7_maternal_100','E7_maternal_070_reference')
    r6=get('E6','context_cv_softmax','uniform')
    rsteps=get('E11','E11_step20000','E11_step5000')
    qauc=qstats['auroc_delta'];qtime=qstats['log_latency_ratio']
    group=stress[(stress.metric=='auroc')&(stress.condition=='noise_0.25')].set_index('method')
    ratio=np.exp(cstats['effect']);ratio_ci=(np.exp(cstats['ci_low']),np.exp(cstats['ci_high']))
    disk=graphs.size_reduction_fraction
    e5_sig=sum(1 for pair in e5['patient_analysis_patient_bootstrap_ci'] if pair[0]>0 or pair[1]<0)
    txt=f"""# nanoMaternalPFN — Verified Retrospective Research Statistical Audit

**Source:** verified review ZIP `{zip_path.name}`  
**ZIP SHA256:** `{hashlib.sha256(zip_path.read_bytes()).hexdigest()}`  
**SageMaker evaluation:** `{manifest['research_job']}`  
**Frozen input SHA256:** `{manifest['research_input_fingerprint']}`  
**Source archive SHA256:** `{manifest['archive_sha256']}`  
**Scope:** Eight frozen retrospective tasks across seven source cohorts; nine measured phases E2, E3, E4, E5, E6, E7, E8, E10, E11. 

## Executive findings

1. **Transfer comparison:** Tiny mixture versus official TabPFN v2: {fci(rq)}. Tiny generic versus TabPFN v2: {fci(rg)}. Neither establishes superiority across source cohorts; source-cohort intervals span zero.
2. **Maternal-prior mixing:** 0% versus 70%: {fci(r70)}. 100% versus 70%: {fci(r100)}. The response is not monotone; more maternal-prior examples do **not** uniformly improve retrospective performance.
3. **Expert routing:** Context CV softmax versus uniform weighting: {fci(r6)}. The mean difference is small; do not claim meaningful routing gains on these tasks.
4. **Training duration:** 20,000 versus 5,000 training steps: {fci(rsteps)}. Training longer does not establish consistent AUROC superiority.
5. **CPU efficiency (E4):** Matched TabPFN v2 to tiny-mixture p50 latency ratio, geometric source-cohort mean **{ratio:.1f}×** [95% cohort bootstrap {ratio_ci[0]:.1f}×–{ratio_ci[1]:.1f}×]; median of 34 paired task/context ratios **{cwide.tabpfn_over_tiny.median():.1f}×**. CPU profile medians are about {cpu[cpu.method=='tiny_mixture'].query_p50_ms.median():.1f} ms for tiny mixture, {cpu[cpu.method=='tabpfn_v2_default'].query_p50_ms.median():.0f} ms for TabPFN v2, and {cpu[cpu.method=='xgboost'].query_p50_ms.median():.2f} ms for XGBoost. Baseline tree/linear models can be faster than tiny PFN on the same x86 CPU; this is NOT a universal fastest-model claim.
6. **Quantization:** Across **34 distinct fixed-shape ONNX graph pairs**, median file-size reduction is **{disk.median()*100:.1f}%** (range {disk.min()*100:.1f}–{disk.max()*100:.1f}%). Across **671 paired context draws**, source-cohort-equal AUROC change (INT8 − FP32) is **{qauc['effect']*100:+.3f} percentage points** (95% cohort bootstrap {qauc['ci_low']*100:+.3f} to {qauc['ci_high']*100:+.3f}). Overall geometric source-cohort-equal p50 latency ratio INT8/FP32 is **{np.exp(qtime['effect']):.3f}** (95% bootstrap {np.exp(qtime['ci_low']):.3f}–{np.exp(qtime['ci_high']):.3f}). Quantization is **not** uniformly faster: performance crosses over with context size (Fig. P2_F05).
7. **Robustness:** At Gaussian noise with SD = 0.25 times the context feature SD, source-cohort-equal AUROC change relative to clean is {group.loc['tiny_mixture','effect']*100:+.2f} pp for tiny mixture and {group.loc['tabpfn_v2_default','effect']*100:+.2f} pp for TabPFN v2; these are controlled synthetic stress conditions, not new clinical cohorts.

## Scientific interpretation and inference unit

- **Independent sampling units for across-source uncertainty:** Seven *source cohorts*, not 29,000+ context draws and not eight independent clinical cohorts. VAT gestational diabetes and VAT delivery are grouped into one underlying source cohort.
- **Paired effects:** Merge identical dataset × context × draw seed × condition. Within each dataset, mean the paired draw deltas; average outcomes/tasks within each source; then take an unweighted mean across the seven source cohorts. Higher AUROC and accuracy are better; lower Brier and ECE are better. Positive reported effects favor the first method.
- **Intervals:** 20,000 deterministic nonparametric resamples of the seven source-cohort-level effects (percentile 95% intervals). Such intervals with seven sources are exploratory and sensitive to cohort mix; they are **not** patient-level, external-population, or regulatory-validity intervals.
- **Hypothesis diagnostics:** Exact two-sided sign-flip permutation distribution over the seven paired source-cohort effects. For the **16 exploratory AUROC model contrasts**, Holm-adjusted p-values are calculated (no preregistered familywise primary endpoint). No causal or definitive superiority claims are licensed by post hoc significance searching.
- **E5 paired patient bootstrap:** The ZIP contains **{len(e5)}** existing aggregate patient-bootstrap analyses (binary outcomes only); **{e5_sig}** individual 95% intervals exclude zero. Those comparisons reuse held-out patients across context draws and are **not {e5_sig} independent clinical discoveries**. The aggregate ZIP does not permit regeneration or independent auditing of individual patient-level bootstrap replicates.
- **Multiclass E5:** There are no binary patient-bootstrap analyses for UCI maternal risk and cardiotocography; the scored draw-level multiclass AUROCs remain available.
- **E3 vs E5:** Hyperparameter-tuned classical models (E3) and PFN comparisons (E5) belong to different evaluation arms. Do not casually pool raw draws across arms as independent studies or claim cross-method randomized comparisons.
- **E4 scope:** Real SageMaker **x86_64 CPU** single-query benchmarking with warmed model and 100 repeated query calls per method/profile. Observed process RSS snapshots are **not** peak allocator high-water; context-fit/model-load time is separate from single-query latency. No physical ARM/Android battery or native RAM results were measured.
- **E10 scope:** ONNX CPU inference; shape-specific model exports and tracing warnings mean that fixed-shape graphs should not be presented as dynamically shape-general. Graph size is measured at distinct dataset/context graph pairs, not independent per-seed duplicates. A same-draw AUROC change near zero does not establish equivalence within a prespecified clinical margin.
- **E1 / E9 / E12 were not executed:** There is no independently recruited external validation cohort, no native ARM physical device, and no prospective clinical outcome study.
- **Privacy:** This report and figures are made only from allowlisted aggregate and per-context-draw metrics; no clinical rows, raw patient predictions, or model weights were loaded. Review company disclosure rules before putting these findings into a public GitHub repository.

## Primary AUROC contrasts (positive favors model A)

| Phase | Model A | Model B | Effect, pp | 95% cluster interval, pp | Exact sign-flip p | Holm p (16 AUROC contrasts) | Cohorts |
|---|---|---|---:|---|---:|---:|---:|
"""
    for row in cs.itertuples(index=False):
        txt+=f"| {row.phase} | {row.model_a} | {row.model_b} | {row.effect*100:+.3f} | [{row.ci_low*100:+.3f}, {row.ci_high*100:+.3f}] | {row.p_signflip_two_sided:.4f} | {row.p_holm_16_auroc_contrasts:.4f} | {row.n_source_cohorts} |\n"
    txt+='''\n## Quantization crossover by context\n\n| Context | Paired draws | INT8/FP32 p50 geometric ratio | 95% cohort bootstrap interval | % of draws where INT8 was faster |\n|---:|---:|---:|---|---:|\n'''
    for r in cdf.itertuples(index=False):
        interval=f"[{r.lo:.3f}, {r.hi:.3f}]" if r.ncohort>=3 else "not estimated (2 cohorts)"
        txt+=f"| {r.context} | {r.n} | {r.ratio:.3f} | {interval} | {100*r.faster_fraction:.1f}% |\n"
    txt+='''\n## Figures\n\n**Paper 1 — Architecture, maternal-prior mixing and retrospective transfer**\n\n- P1_F01: paired cross-cohort AUROC transfer forest with 95% cohort resampling intervals.\n- P1_F02: eight-task model comparison with paired dots (VAT outcomes share a source).\n- P1_F03: controlled training-arm forest.\n- P1_F04: maternal-prior ratio response across seven source cohorts.\n- P1_F05: context-only expert routing forest.\n- P1_F06: training-step budget versus context-size learning curves.\n- P1_F07: robustness to synthetic missingness/noise/class imbalance, cohort-level intervals.\n\n**Paper 2 — CPU efficiency and shape-specific ONNX compression**\n\n- P2_F01: ECDF of matched CPU latency across profiles.\n- P2_F02: CPU matched paired TabPFN v2 versus tiny-mixture latency.\n- P2_F03: observed CPU latency–RSS trade-off.\n- P2_F04: INT8 versus FP32 paired p50 latency scatter.\n- P2_F05: context-dependent INT8 latency crossover.\n- P2_F06: model-size compression versus AUROC change for 34 graph pairs.\n\nAll plots are supplied as 260-dpi PNG and editable vector SVG. Supplementary CSV tables contain paired cohort and task effects, all four scoring metrics, and per-draw **metric differences** (not patient records or original per-patient predictions).\n\n## Suggested paper claims (appropriately limited)\n\n**Paper 1:** *Controlled Synthetic-Prior Design and Retrospective Clinical Transfer in Small Tabular Prior-Data-Fitted Networks*. Emphasize 11 completed controlled training arms, paired retrospective comparisons over seven source cohorts, heterogeneous rather than monotonic prior-mixing effects, and absence of independently recruited external validation.\n\n**Paper 2:** *CPU Inference and Shape-Specific INT8 Quantization Trade-offs for Compact Tabular Prior-Data-Fitted Networks*. Emphasize genuine x86 CPU matched benchmarking, model-size reduction, context-dependent speed crossover, and limits of offline ONNX evidence. Do not claim validated ARM/Android deployment or clinical safety.\n\n## Reproducibility\n\nThe full code is included as `nmpfn_papers_analysis.py` in the analysis ZIP. Rerunning it against the exact SHA256-verified input ZIP regenerates the tables, figures, and report. Reporting, inferential tests and plots do not require raw clinical records.\n'''
    (out/'STATISTICAL_REPORT.md').write_text(txt,encoding='utf-8')
    return txt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    out=args.output
    (out/'figures').mkdir(parents=True,exist_ok=True)
    (out/'tables').mkdir(parents=True,exist_ok=True)
    dfs,cpu,q,e5,manifest,summary=read_data(args.input)
    contrast,cohort,task=prep_contrasts(dfs)
    stress,stressco=prep_e8(dfs)
    q,graphs,qstats=prep_q(q)
    cpu,cwide,cstats=prep_cpu(cpu)
    record_csv(contrast,out/'tables'/'all_paired_contrasts.csv')
    record_csv(cohort,out/'tables'/'paired_effects_by_source_cohort.csv')
    record_csv(task,out/'tables'/'paired_effects_by_task.csv')
    record_csv(stress,out/'tables'/'robustness_effects.csv')
    record_csv(stressco,out/'tables'/'robustness_by_source_cohort.csv')
    record_csv(cpu,out/'tables'/'cpu_method_profiles.csv')
    record_csv(cwide,out/'tables'/'cpu_matched_latency_ratios.csv')
    record_csv(q[['dataset','source_cohort','context','seed','n_real_patients','auroc_delta',
                  'brier_benefit','latency_ratio','log_latency_ratio','log_p99_ratio',
                  'size_reduction_fraction','max_abs_probability_difference']],
               out/'tables'/'int8_fp32_paired_draw_differences.csv')
    record_csv(graphs,out/'tables'/'unique_onnx_graph_sizes.csv')
    record_csv(e5[['task','context','seed','model_a','model_b',
                   'patient_analysis_n_patients','patient_analysis_n_events',
                   'patient_analysis_observed_paired_auroc_difference',
                   'patient_analysis_patient_bootstrap_ci']],
               out/'tables'/'e5_aggregated_binary_patient_bootstraps.csv')
    coverage=[{'phase':p,'n_measured_draws':len(dfs[p]),'n_tasks':dfs[p].dataset.nunique(),
               'n_cohorts':dfs[p].source_cohort.nunique(),
               'n_methods':dfs[p].method.nunique()} for p in PRED]
    record_csv(pd.DataFrame(coverage),out/'tables'/'phase_coverage.csv')
    style()
    plot_e5(contrast,dfs,out);plot_e2(contrast,out);plot_e7(dfs,out);plot_e6(contrast,out)
    plot_e11(dfs,out);plot_e8(stress,out);plot_cpu(cpu,cwide,cstats,out)
    cdf=plot_e10(q,graphs,qstats,out)
    record_csv(cdf,out/'tables'/'int8_context_crossover.csv')
    report=make_report(out,args.input,manifest,contrast,stress,cpu,cwide,cstats,q,graphs,qstats,e5,cdf)
    (out/'PROVENANCE.json').write_text(json.dumps({
       'source_zip_sha256':hashlib.sha256(args.input.read_bytes()).hexdigest(),
       'source_eval_job':manifest['research_job'],'source_input_fingerprint':manifest['research_input_fingerprint'],
       'source_archive_sha256':manifest['archive_sha256'],'research_phases_verified':list(PHASES),
       'independent_source_cohorts':len(COHORTS),
       'bootstrap_replicates_per_contrast':20000,
       'single_cell_patient_data_included':False,
       'statistical_scope':'exploratory source-cohort-level retrospective comparisons; not independent external validation'
    },indent=2)+'\n')
    print('FIGURES',len(list((out/'figures').glob('*.png'))))
    print('TABLES',len(list((out/'tables').glob('*.csv'))))
    print(contrast[contrast.metric=='auroc'][['phase','model_a','model_b','effect','ci_low','ci_high','p_signflip_two_sided','p_holm_16_auroc_contrasts']].round(5).to_string(index=False))
    print('E10 stats',qstats)
    print('CPU speed-ratio stats',cstats)
    print('Report:',out/'STATISTICAL_REPORT.md')

if __name__=='__main__':main()
