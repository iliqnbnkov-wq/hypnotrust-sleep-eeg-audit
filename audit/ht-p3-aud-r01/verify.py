"""Independent contract checks at pinned remediation revision, with only synthetic inputs."""
from __future__ import annotations

from datetime import datetime
from io import BytesIO
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import warnings

import edfio
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from core import metrics, prediction
from core.types import PipelineConfig
from hypnotrust import calibration, uncertainty as u
from hypnotrust.studio import quality, registry, reliability, signal_io
from hypnotrust.studio.ux.integration import WorkstationReview

SHA = "846b67a6938deca3708463fd3eb374b02e463079"
ORDER = ("Wake","N1","N2","N3","REM")
TOL = 1e-12
CHECKS = []

def check(group, name, expected, actual):
    exact = isinstance(expected, (str, bool, list, dict, type(None)))
    passed = expected == actual if exact else math.isclose(expected, actual, abs_tol=TOL, rel_tol=TOL)
    CHECKS.append(dict(finding=group,check=name,expected=expected,actual=actual,
                       passed=bool(passed),abs_tol=None if exact else TOL,rel_tol=None if exact else TOL))

def reject(group, name, operation, *args, **kwargs):
    try:
        operation(*args, **kwargs)
    except Exception as error:
        actual = type(error).__name__
        detail = str(error)
    else:
        actual, detail = "accepted", None
    check(group,name,"ValueError",actual)
    CHECKS[-1]["detail"] = detail

def log_loss_checks():
    ordinary = [1.,0.,1e-16,1e-15,2e-15,.4]
    swap=(3,1,4,0,2)
    classes=[ORDER[i] for i in swap]
    aggregate=[]
    for p in ordinary:
        row=[p,1-p,0,0,0]
        y=["Wake"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            value=metrics.compute_metrics_if_available(
                y,[ORDER[int(np.argmax(row))]],[[row[i] for i in swap]],classes)
        aggregate.append(value["log_loss"])
        check("AUD02-F01",f"true p={p:g}, permuted columns and missing reference classes",
              -math.log(max(1e-15,p)),value["log_loss"])
        check("AUD02-F01",f"log-loss provenance p={p:g}",u.LOG_LOSS_DEFINITION,
              value["metric_definitions"]["log_loss"])
    check("AUD02-F01","no renormalization on accepted near-unit sum",-math.log(.5),
          u.multiclass_log_loss(["Wake"],[[.5,.500000005,0,0,0]],ORDER))
    check("AUD02-F01","loss distinguishes floors from probabilities just above floor",True,
          aggregate[2]==aggregate[3] and aggregate[4]<aggregate[3])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cmp=calibration.compute_calibration_comparison(
            [0,0],[[.8,.05,.05,.05,.05]]*2,[[.8,.05,.05,.05,.05],[.05,.8,.05,.05,.05]],ORDER)
    for label,expected in (("uncalibrated",.2),("calibrated",2/15)):
        check("AUD02-F02",f"{label}: fixed class denominator",expected,cmp[label]["macro_f1"])
    check("AUD02-F02","macro-F1 provenance",{"id":u.MACRO_F1_DEFINITION,"classes":list(ORDER)},
          {"id":cmp["metric_definitions"]["macro_f1"],"classes":cmp["metric_definitions"]["classes"]})

def ece_ref(y,p,conf,definition,n):
    counts=[0]*n
    gaps=[0.]*n
    for target,pred,confidence in zip(y,p,conf):
        if definition==u.ECE_STUDIO_V1:
            bucket=min(math.floor(n*confidence),n-1)
        elif definition==u.ECE_APPLICATION_V1:
            bucket=sum(confidence>i*(1/n) for i in range(1,n))
        elif definition==u.ECE_RESEARCH_V1:
            bucket=sum(confidence>=i*(1/n) for i in range(1,n))
        else:
            bucket=sum(confidence>=i/n for i in range(1,n))
        counts[bucket]+=1
        gaps[bucket]+=float(target==pred)-confidence
    return counts,sum(map(abs,gaps))/len(conf)

def ece_checks():
    grid=[0.,.2,.399,.4,.41,np.nextafter(.6,0).item(),.6,np.nextafter(.6,1).item(),.66,1.]
    y=[0,0,1,0,1,0,1,0,1,0]
    p=[0]*len(y)
    for bins in (3,10):
        for definition in (u.ECE_DECIMAL_V2,u.ECE_APPLICATION_V1,u.ECE_RESEARCH_V1,u.ECE_STUDIO_V1):
            count,score=ece_ref(y,p,grid,definition,bins)
            table=u.calibration_table(y,p,grid,number_of_bins=bins,definition=definition)
            check("AUD02-F05",f"{definition}, {bins} bins: count and exact edges",count,table.Count.tolist())
            check("AUD02-F05",f"{definition}, {bins} bins: independent weighted gap",score,
                  u.expected_calibration_error(y,p,grid,number_of_bins=bins,definition=definition))
            check("AUD02-F05",f"{definition}, {bins} bins: definition metadata",
                  {"ece_definition":definition,"ece_bins":bins},table.attrs)
    c=[.4,.41,.55,.6,.6,1.]
    t=[0,1,0,1,0,0]
    p=[0]*len(t)
    rows=[[x]+[(1-x)/4]*4 for x in c]
    labels=[ORDER[i] for i in t]
    srows=[dict(true=a,predicted=0,p=r,review=False) for a,r in zip(t,rows)]
    for definition in (u.ECE_DECIMAL_V2,u.ECE_APPLICATION_V1):
        _,expected=ece_ref(t,p,c,definition,10)
        check("AUD02-F05",f"core entry {definition}",expected,metrics.compute_metrics_if_available(
              labels,["Wake"]*len(t),rows,list(ORDER),ece_definition=definition)["ece"])
    for definition in (u.ECE_DECIMAL_V2,u.ECE_RESEARCH_V1):
        _,expected=ece_ref(t,p,c,definition,10)
        check("AUD02-F05",f"calibration comparison {definition}",expected,calibration.compute_calibration_comparison(
              t,rows,rows,ORDER,ece_definition=definition)["uncalibrated"]["ece"])
    for definition in (u.ECE_DECIMAL_V2,u.ECE_STUDIO_V1):
        _,expected=ece_ref(t,p,c,definition,10)
        check("AUD02-F05",f"Studio evaluate {definition}",expected,reliability.evaluate(
              srows,"v2",ece_definition=definition)["ece"])
    reject("AUD02-F05","unknown version",u.calibration_table,[0],[0],[.5],definition="unknown")

def invalid_checks():
    valid=[.8,.05,.05,.05,.05]
    config=PipelineConfig(Path("unused-fixture"),("A",),ORDER)
    feature=pd.DataFrame({"A":[1.]})
    variants={"negative":[[1.000000001,-.000000001,0,0,0]],
              "non-unit sum":[[.4,.4,0,0,0]],"NaN":[[math.nan,.2,.3,.2,.3]],
              "Inf":[[math.inf,.2,.3,.2,.3]],"ragged":[valid,[1,0]],"short":[[.4,.6]],
              "numeric strings":[list(map(str,valid))],"extra rows":[valid,valid]}
    for case, bad in variants.items():
        fixed=SimpleNamespace(classes_=ORDER,predict_proba=lambda x, b=bad:b)
        cast=SimpleNamespace(classes_=np.arange(5),predict_proba=lambda x,b=bad:b)
        reject("AUD02-F03",f"predict rejects {case}",prediction.predict_probabilities,fixed,feature,config)
        reject("AUD02-F03",f"calibrator rejects output {case}",calibration.apply_calibrator,cast,[valid])
        reject("AUD02-F03",f"core Brier rejects {case}",metrics.compute_brier_score_multiclass,
               ["Wake"],["Wake"],bad,list(ORDER))
    for bins in (0,-1,True,2.1):
        reject("AUD02-F03",f"core rejects bin count {bins!r}",metrics.compute_expected_calibration_error,
               ["Wake"],["Wake"],[valid],list(ORDER),n_bins=bins)
    dup=("Wake","Wake","N2","N3","REM")
    reject("AUD02-F03","predictor rejects duplicate classifier classes",prediction.predict_probabilities,
           SimpleNamespace(classes_=dup,predict_proba=lambda x:[valid]),feature,config)
    reject("AUD02-F03","calibration comparison rejects fractional label",calibration.compute_calibration_comparison,
           [.1],[valid],[valid],ORDER)
    check("AUD02-F03","probabilities within 1e-8 sum tolerance accepted",
          1.000000005,float(u.validate_probability_matrix([[.5,.500000005]]).sum()))
    # Extra API observation, independent of the original predictor entry-point fix.
    labels=prediction.predict_stages_from_probabilities([[.05,.8,.05,.05,.05]],dup)
    check("OBS01","direct decoder should reject duplicated stage names","ValueError","accepted: "+labels[0])

def reliability_checks():
    base={"stage_order":list(ORDER),"epochs":[{"start":0,"stage":"Wake","review":False}],
          "probabilities":[[.8,.05,.05,.05,.05]],"review_fraction":.2}
    ref=[{"start":0,"stage":"Wake"}]
    broken=base|{"epochs":base["epochs"]+[{"start":30,"stage":"REM","review":False}],
                 "probabilities":base["probabilities"]*2}
    for label,prod in (("short",base|{"probabilities":[[.7,.1,.1,.1]]}),
                       ("extra",base|{"probabilities":[[.8,.05,.05,.05,.05,0]]}),
                       ("argmax mismatch outside intersection",broken),
                       ("nonboolean review",base|{"epochs":[base["epochs"][0]|{"review":"false"}]})):
        reject("AUD02-F04",f"controlled rejection: {label}",reliability.match_epochs,ref,{"v2":base,"v3b":prod})
    swap=(4,0,1,2,3)
    tie=base|{"stage_order":[ORDER[i] for i in swap],"probabilities":[[.4,.4,.1,.05,.05]]}
    by_model,counts=reliability.match_epochs(ref,{"v2":base,"v3b":tie})
    check("AUD02-F04","reorder before argmax tie decision",[0,[.4,.1,.05,.05,.4]],[
          by_model["v3b"][0]["predicted"],by_model["v3b"][0]["p"]])
    night=SimpleNamespace(key="fixture",participant="SIM",night=1)
    settings={"staging":{}}
    analysis={"result":{"variants":{"v2":base,"v3b":broken}},"settings":settings}
    fake=SimpleNamespace(recordings=lambda:[dict(source_key="fixture",id="sample",digest="synthetic")],
                         analysis=lambda i:analysis)
    status=[dict(recording="sample",state="complete",summary={"analyses":{"staging":"fixture"}})]
    with TemporaryDirectory(prefix="ht-r01-") as tmp, patch.multiple(
        reliability,DEVELOPMENT_NIGHTS=[night],approved_night=lambda r:True,approved_path=lambda *a:None,
        verified_annotations=lambda *a:{"epochs":ref,"digest":"synthetic"},
        NightJobs=lambda reg:SimpleNamespace(status=lambda:status)
    ):
        out=Path(tmp)/"qc"
        m=reliability.run(fake,out)
        p=json.loads((out/"reliability_provenance.json").read_text(encoding="utf-8"))
        check("AUD02-F04","Studio run completes and records controlled exclusion",
              [0,1,"invalid_stage_probabilities"],[m["matched_epochs"],m["excluded_recordings"],p["excluded"][0]["reason"]])
        check("AUD02-F05","Studio summary schema and default ECE version",
              ["studio-development-reliability/2",u.ECE_DECIMAL_V2],[m["schema"],m["ece_definition"]])
        reject("AUD02-F05","Studio refuses overwriting different version",reliability.run,
               fake,out,ece_definition=u.ECE_STUDIO_V1)
        historical=reliability.run(fake,Path(tmp)/"historical",ece_definition=u.ECE_STUDIO_V1)
        check("AUD02-F05","Studio separately persists historical definition",u.ECE_STUDIO_V1,historical["ece_definition"])

def fixture(fs,hz):
    i=np.arange(8*fs)
    x=20*np.cos(2*np.pi*10*i/fs)
    x[:4*fs]+=120*np.cos(2*np.pi*hz*i[:4*fs]/fs)
    x=np.round(x,2)
    x[1]+=1.
    x[4*fs+1]+=5.
    edf=edfio.Edf([edfio.EdfSignal(x,fs,label="EEG Synthetic",physical_dimension="uV",
                         physical_range=(-300,300),digital_range=(-30000,30000))],
                  starttime=datetime(2026,1,1).time())
    stream=BytesIO()
    edf.write(stream)
    stream.seek(0)
    return stream,x

def qc_checks():
    for fs,hz in ((100,50),(160,50),(160,60)):
        stream,x=fixture(fs,hz)
        with TemporaryDirectory(prefix="ht-r01-qc-") as tmp, patch.object(
            registry,"default_root",side_effect=AssertionError("default registry forbidden")
        ):
            reg=registry.Registry(Path(tmp))
            participant=reg.register("SIMQC","synthetic")
            rec=reg.recording(reg.import_recording(participant,"synthetic-r01.edf",stream,"synthetic"))
            cfg=quality.DEFAULT_QUALITY|{"line_hz":hz,"window":4.}
            edf=signal_io.open_edf(reg.raw_path(rec["id"]))
            data,flags=quality.scan(edf,rec["channels"],0,8,cfg)
            c=data["mains_coverage"][0]
            key=("assessed_windows","above_threshold_windows","at_or_below_threshold_windows","unavailable_windows")
            check("AUD01-F01",f"{hz}/{fs}: covered, above, below, unavailable",
                  [0,0,0,2] if fs==100 else [2,1,1,0],[c[k] for k in key])
            check("AUD01-F01",f"{hz}/{fs}: explicit frequency, threshold and absence cause",
                  [hz,cfg["line_fraction"],{"mains_band_unavailable":2} if fs==100 else {}],
                  [c["frequency_hz"],c["threshold_fraction"],c["unavailable_reasons"]])
            check("AUD01-F01",f"{hz}/{fs}: mains event count",0 if fs==100 else 1,
                  sum(f["method"]=="mains" for f in flags))
            start=.011 if fs==100 else .009
            stop=start+4
            data,flags=quality.scan(edf,rec["channels"],start,stop,cfg)
            del edf
            aid=reg.save_analysis(rec["id"],"quality",cfg,data,flags)
            saved=reg.analysis(aid)["result"]["features"][0]
            i=round(start*fs); j=round(stop*fs)
            support={"requested_start_s":start,"requested_end_s":stop,"sample_start_s":i/fs,
                     "sample_end_s":j/fs,"sample_start_index":i,"sample_end_index_exclusive":j,
                     "sampling_frequency_hz":fs,"rounding":"nearest-ties-to-even-half-open-v1"}
            check("AUD01-F02",f"{hz}/{fs}: old nominal fields preserved",[start,stop],[saved["start"],saved["end"]])
            check("AUD01-F02",f"{hz}/{fs}: actual sample support persisted",support,saved["sample_support"])
            check("AUD01-F02",f"{hz}/{fs}: time-domain RMS on chosen samples",
                  math.sqrt(math.fsum(v*v for v in x[i:j])/len(x[i:j])),saved["rms"])
            native=WorkstationReview(reg,rec).signals(i/fs,j/fs,(0,))[0]
            check("AUD01-F02",f"{hz}/{fs}: Lab native sample values at actual support",True,
                  bool(np.allclose(x[i:j],native.values,rtol=0,atol=TOL)))
            if fs==160 and hz==50:
                event=next(e for e in reg.events(aid) if e["method"]=="mains")
                check("AUD01-F02","actual support travels with persisted event",support,event["threshold"]["sample_support"])
                code=f"""
from pathlib import Path
import streamlit as st
from hypnotrust.studio.registry import Registry
from hypnotrust.studio.ux.pages_analysis import quality_page
from hypnotrust.studio.ux.shell import UXContext, UXUI
from hypnotrust.studio.ux.tokens import get_tokens
reg=Registry(Path({str(reg.root)!r}))
rec=reg.recording({rec['id']!r})
quality_page(UXContext(UXUI(reg,"en",[rec],rec),get_tokens("light"),"quality",{{}},None,False))
"""
                app=AppTest.from_string(code,default_timeout=45).run()
                check("AUD01-F02","actual Quality page opens without exception",True,not bool(app.exception))
                app.selectbox(key=f"ux_timeline_{aid}_selected").select(event["id"]).run()
                app.button(key="ux_open_"+event["id"]).click().run()
                check("AUD01-F02","workstation navigation completes",True,not bool(app.exception))
                actual=dict(app.session_state.filtered_state)
                check("AUD01-F02","Lab highlighted interval uses actual bounds",[i/fs,j/fs],
                      [actual["ux_selected_evidence"][k] for k in ("start","end")])
                # Older results are represented only by a synthetic structure.
                reg.save_analysis(rec["id"],"quality",cfg,{"window_count":1,"flag_count":0})
                old=AppTest.from_string(code,default_timeout=45).run()
                check("AUD01-F01","older QC payload identified",True,
                      any("not record" in e.value.lower() or "did not record" in e.value.lower() for e in old.caption))
    for vals,reason in (([0.]*640,"mains_no_reference_power"),([0.]*7,"mains_short_window"),
                        ([0.]*639+[math.nan],"mains_invalid_samples")):
        row=quality.measure_window(vals,160,(-300,300),50)
        check("AUD01-F01",f"explicit unavailable reason {reason}",[reason,None],
              [row["mains_unavailable_reason"],row["line_fraction"]])

def main():
    actual=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip()
    if actual!=SHA:
        parent=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD^1"],text=True).strip()
        assert parent==SHA
        paths=subprocess.check_output(["git","-C",str(ROOT),"diff","--name-only",SHA,actual],text=True).splitlines()
        assert all(p.startswith("audit/ht-p3-aud-r01/") for p in paths)
    for group in (log_loss_checks,ece_checks,invalid_checks,reliability_checks,qc_checks):
        group()
    n=sum(not r["passed"] for r in CHECKS)
    print(json.dumps(dict(revision=SHA,checks=CHECKS,passed=len(CHECKS)-n,failed=n),indent=2,ensure_ascii=False))
    return int(n>0)

if __name__=="__main__":
    raise SystemExit(main())
