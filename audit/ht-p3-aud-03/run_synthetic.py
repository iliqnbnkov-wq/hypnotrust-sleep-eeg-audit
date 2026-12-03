"""Audit data scope and leakage with generated inputs, without training or real data."""
from __future__ import annotations

import argparse
from datetime import time
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import edfio
import numpy as np
import pandas as pd

CANDIDATE = "846b67a6938deca3708463fd3eb374b02e463079"
BASE = "7c7bfbb7a8b8a276c70e724e31e5191cc0596af4"
ORDER = ("Wake", "N1", "N2", "N3", "REM")
CHECKS = []

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkout",type=Path,required=True)
args=parser.parse_args()
ROOT=args.checkout.resolve()
sys.path[:0]=[str(ROOT),str(ROOT/"src")]
from hypnotrust import calibration, constants, validation
from hypnotrust.studio import datasets, development, registry, sleep_edf, staging_cache
from hypnotrust.studio.review_backend import ReviewBackend
from hypnotrust.studio.review_store import validate_evidence_revisions

def git(*opts):
    return subprocess.check_output(["git","-C",str(ROOT),*opts]).decode("utf-8").strip()

def check(name,expected,actual,finding=None):
    matched=expected==actual
    CHECKS.append(dict(check=name,expected=expected,actual=actual,
                       status="PASS" if matched else "FINDING" if finding else "UNEXPECTED",
                       finding=finding if not matched else None))

def reject(name,reason,operation,*values,finding=None,**kwargs):
    try:
        operation(*values,**kwargs)
    except ValueError as ex:
        actual="ValueError" if str(ex).startswith(reason) else type(ex).__name__+":unexpected reason"
    except Exception as ex:
        actual=type(ex).__name__
    else:
        actual="accepted"
    check(name,"ValueError",actual,finding)

class Unreadable:
    def read(self, size):
        raise AssertionError("Preflight should reject before reading")

def payload(change=0,*,identity="SYNTHIDENTITY",label="EEG Synthetic",annotated=False):
    fs=32
    x=np.arange(fs*60,dtype=float)%128-64+change
    signal=edfio.EdfSignal(x,fs,label=label,physical_dimension="uV",physical_range=(-128.,128.))
    annotations=[edfio.EdfAnnotation(0,30,"Sleep stage W"),edfio.EdfAnnotation(30,30,"Sleep stage 2")] if annotated else None
    document=edfio.Edf([signal],patient=edfio.Patient(code="SIM",name=identity),
                       starttime=time(0,0),annotations=annotations)
    stream=BytesIO()
    document.write(stream)
    return stream.getvalue()

def storage_and_reports():
    with TemporaryDirectory(prefix="ht-aud03-") as tmp, patch.object(
        registry,"default_root",side_effect=AssertionError("default registry forbidden")
    ):
        root=Path(tmp)
        local_repo=root/"isolated-repo"
        local_repo.mkdir()
        (local_repo/".git").mkdir()
        reject("Registry refuses storage inside synthetic Git repository","registry_inside_git",registry.Registry,
               local_repo/"storage")
        reg=registry.Registry(root/"registry")
        participant=reg.register("SIM-LOCAL","synthetic")
        reserved="subject_"+str(constants.EXCLUDED_TEST_SUBJECTS[0])
        reserve_edf="SC"+str(400+constants.EXCLUDED_TEST_SUBJECTS[0])+"SYN-PSG.edf"
        reject("Reserved identity as participant rejected","protected_recording",reg.register,reserved)
        reject("Reserved identity in notes rejected","protected_recording",reg.register,"SIM-SECOND","",reserved)
        for label,name,dataset,reason in (
            ("reserved filename",reserve_edf,"synthetic","protected_recording"),
            ("unknown development filename","fictional-test.edf","sleep_edf","development_only"),
            ("unavailable dataset","generated.edf","shhs","dataset_unavailable"),
            ("disallowed file type","generated.csv","synthetic","unsupported_file"),
        ):
            reject("Import preflight blocks "+label,reason,reg.import_recording,participant,name,Unreadable(),dataset)
        check("Rejected imports left registry and disk empty",[0,0],[len(reg.recordings()),len(list(reg.raw.iterdir()))])
        reject("Invalid/path-like ID rejected at registry storage","unknown_recording",reg.raw_path,"../fixture")
        raw=payload(label="EEG SIMLABEL",annotated=True)
        a=reg.import_recording(participant,"synthetic-a.edf",BytesIO(raw),"synthetic",notes="SIMREGNOTE")
        b=reg.import_recording(participant,"synthetic-b.edf",BytesIO(payload(4)),"synthetic")
        review=ReviewBackend(reg)
        check("Manual import keeps EDF byte-for-byte unchanged",True,reg.raw_path(a).read_bytes()==raw)
        check("Synthetic patient header marker remains in local managed copy",True,
              b"SYNTHIDENTITY" in reg.raw_path(a).read_bytes()[:256])
        check("Stored EDF path uses opaque registry identifier",True,reg.raw_path(a).name==a+".edf")
        reject("Companion import requires explicit confirmation","confirm_annotation",reg.attach_annotations,
               a,"synthetic-hyp.edf",Unreadable())
        reject("Reserved companion filename rejected before read","protected_recording",reg.attach_annotations,
               a,reserve_edf,Unreadable(),confirmed=True)
        reject("Identical bytes cannot be registered again as another record","duplicate_recording",reg.import_recording,
               participant,"synthetic-duplicate.edf",BytesIO(raw),"synthetic")

        context=review.context(a)
        request={"recording":a,"recording_sha256":context["recording_sha256"],"start":0.0,"end":.5,
                 "channel_indices":(0,),"sampling":"native"}
        check("Authorized bound synthetic signal is readable",16,len(review.signal(request)["channels"][0]["values"]))
        reject("Valid identifier with different digest cannot retrieve samples","review_invalid_context",review.signal,
               request|{"recording_sha256":"0"*64})
        reject("Different context participant rejected","review_invalid_context",review.hypnograms,
               context|{"participant":"SIM-OTHER"})
        reject("Time beyond synthetic recording rejected","invalid_window",review.signal,request|{"end":61.0})
        reject("Channel outside bound recording rejected","invalid_window",review.signal,request|{"channel_indices":(1,)})
        check("Default batch analysis ignores manual synthetic records",[],development.batch_analyze(reg,"quality"))
        fake_unapproved=reg.recording(a)|{"dataset":"sleep_edf"}
        reject("Review excludes unproven development metadata","outside_development",
               ReviewBackend(type("Store",(),{"recording":lambda self, ident:fake_unapproved})()).context,a)
        with patch.object(staging_cache,"staging_signature",side_effect=AssertionError("must fail first")):
            reject("Cache prohibits unapproved input before model or runtime access","outside_development",
                   staging_cache.cached_stage_versions,reg,reg.recording(a))

        qa=reg.save_analysis(a,"quality",{"channel_ids":[0]},
                             {"features":[{"private_fixture":"SIMWINDOW"}],"scan_start":0,"scan_end":30})
        qb=reg.save_analysis(b,"quality",{"channel_ids":[0]}, {"scan_start":0,"scan_end":30})
        reject("Evidence revision from second recording can't bind to first","review_invalid_revisions",
               validate_evidence_revisions,reg,a,{"quality":qb})
        reject("Stale report context cannot export after new evidence","review_context_stale",review.report,context,"json","en")
        exported=review.report(review.context(a),"json","en")
        doc=json.loads(exported)
        check("Export excludes raw patient header, local paths and recording notes",False,
              any(marker in exported for marker in (b"SYNTHIDENTITY",b"SIMREGNOTE",str(reg.root).encode())))
        check("Export omits QC window array and second revision",False,
              b"SIMWINDOW" in exported or qb.encode() in exported)
        check("Export carries linkable pseudonym, digest and free-text channel label",
              [participant,sha256(raw).hexdigest(),"EEG SIMLABEL"],
              [doc["recording"]["participant"],doc["recording"]["digest"],doc["recording"]["channels"][0]["label"]])
        check("QC revision still bound to same recording",qa,doc["analyses"]["quality"]["id"])
        reg.raw_path(b).write_bytes(payload(7))
        context_b=review.context(b)
        reject("Modified synthetic EDF rejected before bounded sample return","review_source_unverified",review.signal,
               request|{"recording":b,"recording_sha256":context_b["recording_sha256"]})

def development_scope():
    with TemporaryDirectory(prefix="ht-aud03-dev-") as tmp:
        root=Path(tmp)
        reg=registry.Registry(root/"registry")
        incoming=root/"incoming"
        incoming.mkdir()
        data=payload(10,annotated=True)
        hyp=payload(11,annotated=True)
        psg=sleep_edf.Asset("SC4001SIM-PSG.edf",sha256(data).hexdigest(),len(data)+10)
        hypnogram=sleep_edf.Asset("SC4001SIM-Hypnogram.edf",sha256(hyp).hexdigest(),len(hyp)+10)
        night=sleep_edf.Night("SIM-DEV",1,psg,hypnogram)
        (incoming/psg.name).write_bytes(data)
        (incoming/"unrelated-synthetic.edf").write_bytes(data)
        assets={p.name:p for p in (psg,hypnogram)}
        with patch.multiple(sleep_edf,ASSETS=assets,NIGHTS_BY_KEY={night.key:night}), patch.object(
            registry,"NIGHTS_BY_KEY",{night.key:night}
        ), patch.object(development,"DEVELOPMENT_NIGHTS",(night,)):
            check("Development discovery looks for exact manifest asset",1,len(sleep_edf.local_files([incoming],psg)))
            foreign=sleep_edf.Asset("unrelated-synthetic.edf",psg.digest,psg.size_limit)
            reject("Unmanifested asset is not probed","outside_development",sleep_edf.local_files,[incoming],foreign)
            wrong=payload(12,annotated=True)
            reject("Managed development import rejects incorrect payload digest","checksum_mismatch",
                   reg.import_recording,night.participant,psg.name,BytesIO(wrong),"sleep_edf",night=night)
            check("Digest rejection cleaned temporary files",0,len(list(reg.raw.iterdir())))
            got=development.import_development(reg,[incoming])
            check("Exact allowlisted synthetic study import",["imported","not_local"],
                  [got[0]["recording_status"],got[0]["annotation_status"]])
            item=reg.recording(got[0]["recording"])
            check("Source key, participant and digest are bound",True,
                  sleep_edf.approved_night(item)==night and staging_cache.approved_path(reg,item)==reg.raw_path(item["id"]))
            for field,value in (("dataset","local"),("cohort","other"),("participant","SIM-OTHER"),
                                ("digest","0"*64),("night",2),("source_key","other")):
                check("Altered development "+field+" loses approval",True,
                      sleep_edf.approved_night(item|{field:value}) is None)
            reject("Managed companion rejects wrong bytes","checksum_mismatch",reg.attach_annotations,
                   item["id"],hypnogram.name,BytesIO(data),confirmed=True,night=night)
            check("Wrong companion left no authoritative reference",None,reg.latest_annotations(item["id"]))
            reg.raw_path(item["id"]).write_bytes(wrong)
            reject("Cached developer stage path rechecks source content","checksum_mismatch",
                   staging_cache.approved_path,reg,item)

def cohort_metadata(slot):
    fields={col:1.0 for col in validation.EXPECTED_BASELINE_COLUMNS}
    fields.update(Subject=slot,Recording=1,Epoch=0,Stage="Wake")
    return pd.DataFrame([fields],columns=validation.EXPECTED_BASELINE_COLUMNS)

def oof_guards():
    audit_key=constants.EXCLUDED_TEST_SUBJECTS[0]
    cfg={"n_estimators":1,"max_depth":1,"min_samples_leaf":1,"class_weight":None,"random_state":11}
    cv={"n_splits":3,"shuffle":False,"random_state":None}
    frame=pd.DataFrame({"Subject":[audit_key],"Recording":[1],"Epoch":[0],"Stage":["Wake"],"probe":[0]})
    with patch.object(calibration,"StratifiedGroupKFold",side_effect=AssertionError("reached split")), patch.object(
        calibration,"LogisticRegression",side_effect=AssertionError("reached calibrator")
    ):
        reject("OOF blocks reserved integer ID before split","generate_oof_probabilities:",
               calibration.generate_oof_probabilities,frame,["probe"],"Stage","Subject",cfg,cv)
        cal_frame=frame.assign(**dict(zip(calibration.OOF_PROB_COLUMNS,([.2],)*5)))
        reject("Calibrator blocks reserved integer ID before model","fit_calibrator:",
               calibration.fit_calibrator,cal_frame,list(calibration.OOF_PROB_COLUMNS),"Stage")
        text=frame.assign(Subject=str(audit_key))
        reject("OOF blocks text-form reserved ID before split","generate_oof_probabilities:",
               calibration.generate_oof_probabilities,text,["probe"],"Stage","Subject",cfg,cv,finding="F01")
        text_cal=cal_frame.assign(Subject=str(audit_key))
        reject("Calibrator blocks text-form reserved ID before model","fit_calibrator:",
               calibration.fit_calibrator,text_cal,list(calibration.OOF_PROB_COLUMNS),"Stage",finding="F01")
    validation.validate_feature_dataframe(cohort_metadata(str(audit_key)))
    check("Generic feature validator permits integer-like subject strings without cohort constraint",True,True)
    reject("Explicit feature-development allowlist blocks equivalent text ID","Unexpected subject IDs",
           validation.validate_feature_dataframe,cohort_metadata(str(audit_key)),allowed_subjects={0,1,2})

    rows=[]
    for person in (101,102,103,104,105,106):
        for recording in (1,2):
            for class_index,stage in enumerate(ORDER):
                rows.append(dict(Subject=person, Recording=recording, Epoch=class_index, Stage=stage,
                                 sample=len(rows),session=f"sim-{person}-{recording}"))
    frame=pd.DataFrame(rows)
    plans=[]

    class Probe:
        """Records rows at the API boundary. There is no model and no learning."""
        classes_=np.asarray(ORDER)
        def __init__(self,**options):
            self.inputs=set()
        def fit(self,X,y):
            self.inputs=set(X[:,0].tolist())
        def predict_proba(self,X):
            plans.append((self.inputs,set(X[:,0].tolist())))
            return np.tile([.6,.1,.1,.1,.1],(len(X),1))

    for group in ("Subject","session"):
        plans.clear()
        with patch.object(calibration,"RandomForestClassifier",Probe):
            scored=calibration.generate_oof_probabilities(frame,["sample"],"Stage",group,cfg,cv)
        assert len(scored)==len(frame)
        check(f"OOF {group}: all rows validated exactly once",list(range(len(frame))),
              sorted(i for _,kept in plans for i in kept))
        check(f"OOF {group}: row disjoint in all folds",True,all(not fit&kept for fit,kept in plans))
        subjects=lambda indices:{int(frame.loc[i,"Subject"]) for i in indices}
        overlaps=[len(subjects(fit)&subjects(kept)) for fit,kept in plans]
        check(f"OOF {group}: participants disjoint in each fold",[0]*cv["n_splits"],overlaps,
              "F02" if group=="session" else None)

def get_metadata():
    all_paths=git("ls-tree","-r","--name-only",REV).splitlines()
    reserved=constants.EXCLUDED_TEST_SUBJECTS[0]
    pattern=re.compile(rf"subject[ _-]*0?{reserved}|SC4(?:0{reserved}|1[0-9])",re.I)
    c=sum(bool(pattern.search(x)) and bool(re.search(r"(^|/)results?/|\.(csv|json|npz|parquet)$",x))
          for x in all_paths)
    signals=sum(x.lower().endswith((".edf",".edf+",".bdf")) for x in all_paths)
    return {"tracked_candidate_paths_by_name":c,"tracked_raw_file_extensions":signals}

REV=git("rev-parse","HEAD")
if REV not in (BASE,CANDIDATE):
    if git("rev-parse","HEAD^1") not in (BASE,CANDIDATE):
        raise ValueError("Verification checkout is not pinned")
    REV=git("rev-parse","HEAD^1")
metadata=get_metadata()
with TemporaryDirectory(prefix="ht-aud03-lib-") as support, patch.dict(
    os.environ, {"_MNE_FAKE_HOME_DIR": support, "MNE_DONTWRITE_HOME": "true"}
):
    for task in (storage_and_reports,development_scope,oof_guards):
        task()
counts={s:sum(r["status"]==s for r in CHECKS) for s in ("PASS","FINDING","UNEXPECTED")}
print(json.dumps(dict(revision=REV,count=counts,git_metadata=metadata,checks=CHECKS),
                 ensure_ascii=False,indent=2,allow_nan=False))
sys.exit(2 if counts["UNEXPECTED"] else int(counts["FINDING"]>0))
