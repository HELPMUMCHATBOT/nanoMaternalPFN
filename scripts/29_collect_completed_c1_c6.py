#!/usr/bin/env python3
"""Retrieve ONE completed SageMaker C1-C6 job and audit ALL measured outputs.

This tool is read-only against AWS. It NEVER submits a training job.
It checks job completion, output phase flags, 160 actual configurations,
25k distillation steps, draw coverage, measured macro tables and
paired descriptive cohort-bootstrap contrasts. Produces a single ZIP.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

EXPECTED_DATASETS=(
    "uci_maternal_risk","vat_gdm","vat_delivery","low_birth_weight",
    "cardiotocography","pima_diabetes","tpehg_preterm","ctu_cord_acidemia",
)
COHORT_BY_TASK={
    "vat_gdm":"vat", "vat_delivery":"vat",
    **{x:x for x in EXPECTED_DATASETS if x not in ("vat_gdm","vat_delivery")},
}
REQUIRED_OUTPUTS=(
    "phase_status.json", "measured_synthetic_training.json",
    "common_probe_ranking.json", "distillation_measured.json",
    "runtime_versions.json", "real_data_summary.csv",
    "real_data_all_draws.csv",
)
METRICS=("auroc","accuracy","brier","ece15")
LOWER_BETTER={"brier","ece15"}
COMPARATORS=("tabpfn_v2_default","tabpfn_v2_single")
RESEARCH_METHODS=(
    "adaptive_tiny","adaptive_tiny_three","adaptive_tiny_four",
    "adaptive_base","adaptive_base_three","adaptive_base_four",
    "v3_selected_tiny","distilled_tiny",
)


def sha256(path):
    digest=hashlib.sha256()
    with open(path,"rb") as handle:
        for chunk in iter(lambda:handle.read(4*1024*1024),b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_s3(uri):
    if not uri.startswith("s3://") or "/" not in uri[5:]:
        raise ValueError("expected S3 object URI")
    return tuple(uri[5:].split("/",1))


def safe_extract(archive, dest):
    dest=Path(dest).resolve()
    dest.mkdir(parents=True,exist_ok=True)
    with tarfile.open(archive,"r:gz") as tar:
        for info in tar:
            if not info.isfile():
                raise RuntimeError("SageMaker artifact has unsupported archive entry: "+info.name)
            path=(dest/info.name).resolve()
            if not path.is_relative_to(dest):
                raise RuntimeError("unsafe archive entry: "+info.name)
            path.parent.mkdir(parents=True,exist_ok=True)
            f=tar.extractfile(info)
            if f is None:
                raise RuntimeError("cannot read archive entry: "+info.name)
            with path.open("wb") as out:
                shutil.copyfileobj(f,out)


def verify_outputs(root):
    root=Path(root)
    missing=[name for name in REQUIRED_OUTPUTS if not (root/name).is_file()]
    if missing:
        raise RuntimeError("SageMaker completed but measured output artifacts missing: "+", ".join(missing))
    phase=json.loads((root/"phase_status.json").read_text())
    flags=("synthetic_training","synthetic_selection","distillation",
           "real_data_evaluation","all_stages_complete")
    if any(phase.get(flag) is not True for flag in flags):
        raise RuntimeError("SageMaker returned completed status without completed study phase flags")
    synthetic=json.loads((root/"measured_synthetic_training.json").read_text())
    if not isinstance(synthetic,list) or len(synthetic)!=160:
        raise RuntimeError(f"expected 160 measured configurations, found {len(synthetic) if isinstance(synthetic,list) else 'non-list'}")
    ids=[item["id"] for item in synthetic]
    if len(set(ids))!=160:
        raise RuntimeError("duplicate synthetic experiment IDs")
    for item in synthetic:
        if int(item["completed_optimizer_steps"])!=int(item["steps"]):
            raise RuntimeError("unfinished synthetic optimizer budget")
        if bool(item.get("clinical_auroc_measured", True)):
            raise RuntimeError("synthetic report mislabels clinical AUROC")
        if not np.isfinite(float(item["heldout_synthetic_loss"])):
            raise RuntimeError("nonfinite synthetic held-out validation")
    budgets=sorted({int(row["steps"]) for row in synthetic})
    if budgets!=[2500,5000,10000,25000]:
        raise RuntimeError("wrong synthetic training budgets: "+str(budgets))
    trajectories={row["training_trajectory_id"] for row in synthetic}
    if len(trajectories)!=40:
        raise RuntimeError("expected 40 actual optimizer trajectories")
    student=json.loads((root/"distillation_measured.json").read_text())
    if int(student["steps_completed"])!=25000:
        raise RuntimeError("full student distillation not completed")
    if not student.get("validation_history"):
        raise RuntimeError("distillation missing measured validation history")
    ranking=json.loads((root/"common_probe_ranking.json").read_text())
    if len(ranking)!=160:
        raise RuntimeError("synthetic probe ranking incomplete")
    return {"phase_status":phase,"synthetic_configurations":160,
            "trajectories":40,"distillation_steps":25000,
            "ranking_configs":len(ranking)}


def audit_draws(frame):
    required={"dataset","method","context","seed",*METRICS,"fit_ms","predict_ms"}
    absent=required-set(frame.columns)
    if absent:
        raise RuntimeError("raw clinical results missing fields: "+str(sorted(absent)))
    if frame.duplicated(["dataset","method","context","seed"]).any():
        raise RuntimeError("duplicate method/context draw records in clinical results")
    for metric in (*METRICS,"fit_ms","predict_ms"):
        frame[metric]=pd.to_numeric(frame[metric],errors="coerce")
    if not (frame["context"].isin([16,32,64,128,256,512])).all():
        raise RuntimeError("invalid frozen context budget")
    if not set(frame["dataset"]).issubset(set(EXPECTED_DATASETS)):
        raise RuntimeError("unknown frozen cohort/task label")
    expected_methods={
        "adaptive_tiny","adaptive_tiny_three","adaptive_tiny_four",
        "adaptive_base","adaptive_base_three","adaptive_base_four",
        "tiny_mixture","base_mixture","v3_selected_tiny","distilled_tiny",
        "logistic","random_forest","xgboost","lightgbm",
        "tabpfn_v2_single","tabpfn_v2_default",
    }
    if not set(frame["method"]).issubset(expected_methods):
        raise RuntimeError("unexpected method in frozen benchmark")
    if (frame[["fit_ms","predict_ms"]]<0).any().any():
        raise RuntimeError("negative measured model timings")
    coverage=(frame.groupby(["dataset","method"]).size()
              .unstack(fill_value=0)
              .reindex(index=EXPECTED_DATASETS,columns=sorted(expected_methods),fill_value=0))
    coverage.index.name="dataset"
    complete=(coverage>0).all().all()
    return coverage, bool(complete), expected_methods


def analyze(frame, out, resamples=10000):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    raw=frame.copy()
    coverage,complete,methods=audit_draws(raw)
    coverage.to_csv(out/"task_method_coverage.csv")
    rows=[]
    for (dataset,method),part in raw.groupby(["dataset","method"],sort=True):
        item={"dataset":dataset,"method":method,"n_draws":len(part)}
        for m in METRICS:
            z=part[m].to_numpy(dtype=float)
            finite=z[np.isfinite(z)]
            item[m]=float(np.mean(finite)) if len(finite) else float("nan")
            item[m+"_n"]=int(len(finite))
        item["mean_fit_ms"]=float(part["fit_ms"].mean())
        item["mean_predict_ms"]=float(part["predict_ms"].mean())
        rows.append(item)
    task=pd.DataFrame(rows)
    task.to_csv(out/"per_task_method_measured.csv",index=False)
    macro=[]
    for method,part in task.groupby("method"):
        record={"method":method,"n_tasks_with_records":int(len(part)),
                "n_distinct_source_cohorts":len({COHORT_BY_TASK[x] for x in part.dataset})}
        for metric in METRICS:
            valid=part[metric].dropna()
            record[metric+"_macro"]=float(valid.mean()) if len(valid) else float("nan")
            record[metric+"_n_tasks"]=len(valid)
        macro.append(record)
    macro=pd.DataFrame(macro).sort_values("auroc_macro",ascending=False)
    macro.to_csv(out/"macro_measured_leaderboard.csv",index=False)
    by_context=(raw.groupby(["method","context"],as_index=False)
                   .agg(n_draws=("seed","size"),auroc=("auroc","mean"),
                        brier=("brier","mean"),ece15=("ece15","mean"),
                        accuracy=("accuracy","mean"),
                        mean_fit_ms=("fit_ms","mean"),
                        mean_predict_ms=("predict_ms","mean")))
    by_context.to_csv(out/"context_measured_leaderboard.csv",index=False)
    contrasts=[]
    datasets_seen=sorted(set(raw.dataset))
    groups_seen=sorted({COHORT_BY_TASK[d] for d in datasets_seen})
    rng=np.random.default_rng(20261115)
    for compare in COMPARATORS:
        other=raw.loc[raw.method==compare]
        for method in sorted(set(raw.method)-{compare}):
            left=raw.loc[raw.method==method]
            matched=left.merge(
                other,on=["dataset","context","seed"],suffixes=("_a","_b"),
                validate="one_to_one",
            )
            if matched.empty:
                continue
            for subset,part in (("all",matched),
                                ("low_context_16_32_64",matched.loc[matched.context<=64])):
                for metric in METRICS:
                    x=part[metric+"_a"].to_numpy(dtype=float)
                    y=part[metric+"_b"].to_numpy(dtype=float)
                    effect=y-x if metric in LOWER_BETTER else x-y
                    valid=np.isfinite(effect)
                    if not valid.any():
                        continue
                    work=part.loc[valid,["dataset"]].copy()
                    work["effect"]=effect[valid]
                    # Average context draws within tasks first; then paired
                    # tasks in a shared cohort. VAT GDM/delivery is ONE source.
                    per_task=work.groupby("dataset").effect.mean()
                    per_cohort={}
                    for cohort in sorted({COHORT_BY_TASK[t] for t in per_task.index}):
                        components=[float(v) for t,v in per_task.items() if COHORT_BY_TASK[t]==cohort]
                        per_cohort[cohort]=float(np.mean(components))
                    values=np.array(list(per_cohort.values()))
                    if len(values)>=2:
                        samples=rng.choice(values,size=(resamples,len(values)),replace=True)
                        low,high=np.quantile(samples.mean(axis=1),[.025,.975])
                    else:
                        low=high=float("nan")
                    contrasts.append({
                        "method":method,"comparator":compare,"metric":metric,
                        "scope":subset,"direction":"positive_favors_method",
                        "paired_draws":int(valid.sum()),"paired_tasks":len(per_task),
                        "paired_independent_source_cohorts":len(per_cohort),
                        "mean_task_macro_difference":float(np.mean(per_task)),
                        "mean_source_cohort_difference":float(values.mean()),
                        "cluster_bootstrap_ci_lower_95":float(low),
                        "cluster_bootstrap_ci_upper_95":float(high),
                        "exploratory":True,
                    })
    pair=pd.DataFrame(contrasts)
    pair.to_csv(out/"paired_cluster_bootstrap_measured.csv",index=False)
    info={
        "raw_draw_records":len(raw),
        "methods_observed":sorted(set(raw.method)),
        "datasets_observed":datasets_seen,
        "independent_source_cohorts_observed":groups_seen,
        "all_eight_tasks_and_sixteen_methods_have_draws":complete,
        "total_required_method_task_cells":len(EXPECTED_DATASETS)*len(methods),
        "observed_nonempty_method_task_cells":int((coverage>0).sum().sum()),
        "exploratory_not_confirmatory":True,
        "ci_interpretation":"Descriptive bootstrap over 7 or fewer source-cohort-level effects, not confirmatory generalization CI; VAT GDM and delivery share one cohort.",
        "no_external_patient_level_uncertainty_estimated":True,
        "missing_coverage_cells":[
            {"dataset":d,"method":m} for d in coverage.index
            for m in coverage.columns if int(coverage.loc[d,m])==0
        ],
        "n_cluster_bootstrap_resamples":resamples,
    }
    (out/"audit.json").write_text(json.dumps(info,indent=2)+"\n")
    lines=[
        "# nanoMaternalPFN C1-C6 — measured completion report",
        "",
        "**Source:** completed SageMaker artifact files; no estimated scores.",
        "",
        f"- Observed draw records: **{len(raw):,}**",
        f"- Observed methods: **{len(set(raw.method))}**",
        f"- Tasks with results: **{len(datasets_seen)} / 8**",
        f"- Unique source cohorts represented: **{len(groups_seen)} / 7**",
        f"- Complete task-by-method coverage: **{'YES' if complete else 'NO'}**",
        "",
        "## Macro AUROC leaderboard",
        "",
        "| Method | Macro AUROC | Tasks contributing |",
        "|---|---:|---:|",
    ]
    for item in macro.itertuples():
        val="n/a" if not math.isfinite(item.auroc_macro) else f"{item.auroc_macro:.4f}"
        lines.append(f"| {item.method} | {val} | {item.auroc_n_tasks} |")
    lines.extend(["","## Paired measured AUROC versus TabPFN v2 Default",
                  "","Positive difference favors the named method.",
                  "Context draws are paired; cluster uncertainty is exploratory with only seven source cohorts.",
                  "","| Method | Paired mean difference | Source cohort CI 95% | Shared draws | Cohorts |",
                  "|---|---:|---:|---:|---:|"])
    auroc=pair.loc[(pair.comparator=="tabpfn_v2_default")&
                   (pair.metric=="auroc")&(pair.scope=="all")]
    for item in auroc.sort_values("mean_source_cohort_difference",ascending=False).itertuples():
        lo=item.cluster_bootstrap_ci_lower_95
        hi=item.cluster_bootstrap_ci_upper_95
        ci=(f"[{lo:+.4f}, {hi:+.4f}]" if math.isfinite(lo) else "not estimable")
        lines.append(f"| {item.method} | {item.mean_source_cohort_difference:+.4f} | {ci} | {item.paired_draws} | {item.paired_independent_source_cohorts} |")
    lines.extend([
        "","## Evidence and limitations",
        "",
        "- These are retrospective exploratory comparisons on previously inspected datasets, **not** independent confirmatory clinical validation.",
        "- Task-level means and paired draw comparisons are measured; drawing 20 contexts on the same cohort does not produce 20 independent studies.",
        "- VAT GDM and VAT Delivery share the same source cohort; cluster intervals aggregate them before resampling.",
        "- A positive point estimate or an interval crossing zero does not establish superiority, equivalence, or noninferiority.",
        "- Missing task/method coverage is explicitly listed in `audit.json`; no missing scores are filled in.",
        "- Standalone Tiny versus adaptive multi-checkpoint resource claims require separately matched profiling.",
    ])
    (out/"measured_report.md").write_text("\n".join(lines)+"\n")
    return info


def collect(boto_session, job_name, out):
    client=boto_session.client("sagemaker")
    detail=client.describe_training_job(TrainingJobName=job_name)
    status=detail["TrainingJobStatus"]
    if status!="Completed":
        raise RuntimeError(f"SageMaker job is not Completed: {status}, reason={detail.get('FailureReason')}")
    model_uri=detail["ModelArtifacts"].get("S3ModelArtifacts")
    if not model_uri:
        raise RuntimeError("Completed SageMaker job lacks model.tar.gz URI")
    bucket,key=split_s3(model_uri)
    if not key.endswith("/output/model.tar.gz"):
        raise RuntimeError("Unexpected SageMaker model artifact location: "+key)
    output_key=key[: -len("model.tar.gz")] + "output.tar.gz"
    s3=boto_session.client("s3")
    out=Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("choose a new empty --output directory; refusing to replace measured results")
    out.mkdir(parents=True,exist_ok=True)
    output_tar=out/"sagemaker_output.tar.gz"
    model_tar=out/"sagemaker_model.tar.gz"
    s3.download_file(bucket,output_key,str(output_tar))
    s3.download_file(bucket,key,str(model_tar))
    safe_extract(output_tar,out/"measured")
    safe_extract(model_tar,out/"models")
    verification=verify_outputs(out/"measured")
    frame=pd.read_csv(out/"measured"/"real_data_all_draws.csv")
    audit=analyze(frame,out/"analysis")
    metadata={
        "job_name":job_name,"status":status,
        "training_start_time":str(detail.get("TrainingStartTime")),
        "training_end_time":str(detail.get("TrainingEndTime")),
        "training_instance":detail.get("ResourceConfig",{}).get("InstanceType"),
        "output_s3":f"s3://{bucket}/{output_key}",
        "model_s3":model_uri,
        "output_sha256":sha256(output_tar),
        "model_sha256":sha256(model_tar),
        "provenance":verification,
        "coverage":audit,
    }
    (out/"completed_job_provenance.json").write_text(json.dumps(metadata,indent=2)+"\n")
    zip_path=out.parent/(out.name+"_COMPLETE_MEASURED_BUNDLE.zip")
    if zip_path.exists():
        raise FileExistsError("output ZIP already exists, refusing overwrite")
    with zipfile.ZipFile(zip_path,"w",zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for file in sorted(out.rglob("*")):
            if file.is_file():
                archive.write(file,arcname=file.relative_to(out))
    return {"completed_job":job_name,"bundle":str(zip_path),
            "measured_report":str(out/"analysis"/"measured_report.md"),
            "synthetic_configs":verification["synthetic_configurations"],
            "distillation_steps":verification["distillation_steps"],
            "raw_draw_records":audit["raw_draw_records"],
            "complete_task_method_coverage":audit["all_eight_tasks_and_sixteen_methods_have_draws"]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--job-name",default="nanomaternalpfn-allc1c6-20261113-135846")
    p.add_argument("--region",default="us-east-1")
    p.add_argument("--output",default="artifacts/results/c1_c6_completed_20261113")
    a=p.parse_args()
    import boto3
    print(json.dumps(collect(boto3.Session(region_name=a.region),a.job_name,a.output),indent=2))


if __name__=="__main__":
    main()
