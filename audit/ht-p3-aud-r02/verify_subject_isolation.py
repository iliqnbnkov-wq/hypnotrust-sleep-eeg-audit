"""Independent, synthetic-only subject isolation and historical compatibility checks."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

PIN = "57815e9bccb35285ddc56d014b8327c0c5aa10ed"
PRIOR = "846b67a6938deca3708463fd3eb374b02e463079"
RELEASE = "7c7bfbb7a8b8a276c70e724e31e5191cc0596af4"
ORIGINAL = "26fef048254e1eac61cb5f160c226b74eb34c7aa"
ORDER = ("Wake","N1","N2","N3","REM")
PERM = (3,1,4,0,2)
CV = {"n_splits":5,"shuffle":True,"random_state":42}
MODEL = {"n_estimators":1,"max_depth":1,"min_samples_leaf":1,"class_weight":None,"random_state":42}
CHECKS=[]

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--checkout",type=Path,required=True)
p.add_argument("--mode",choices=("isolation","historical","regressions"),default="isolation")
args=p.parse_args()
root=args.checkout.resolve()
sys.path[:0]=[str(root),str(root/"src")]

from core import prediction
from core.types import PipelineConfig
from hypnotrust import calibration, constants, validation

def git(path,*a):
    return subprocess.check_output(["git","-C",path,*a])
sha=git(root,"rev-parse","HEAD").decode().strip()
if sha not in (PIN,PRIOR,RELEASE):
    parent=git(root,"rev-parse","HEAD^1").decode().strip()
    assert parent in (PIN,PRIOR,RELEASE)
    assert all(x.startswith("audit/") for x in git(root,"diff","--name-only",parent,sha).decode().splitlines())
    sha=parent

def check(group,name,expected,actual):
    CHECKS.append(dict(finding=group,check=name,expected=expected,actual=actual,
                       passed=bool(expected==actual)))

def reject(group,name,operation,*values,contains=None,**kwargs):
    try:
        operation(*values,**kwargs)
    except ValueError as ex:
        check(group,name,"ValueError",type(ex).__name__ if contains is None or contains in str(ex)
              else "ValueError with unexpected reason")
    except Exception as ex:
        check(group,name,"ValueError",type(ex).__name__)
    else:
        check(group,name,"ValueError","accepted")

def fixture(mixed=False):
    data=[]
    for person in range(9):
        for rec in (1,2):
            for ix,label in enumerate(ORDER):
                for ep in range(1+((person+ix+rec)%3)):
                    ids=(person,f" 00{person} ",float(person),np.int64(person))
                    entry=ids[(rec+ix+ep)%len(ids)] if mixed else person
                    data.append(dict(Subject=entry,Recording=rec,Epoch=ix*3+ep,Stage=label,
                                     subject_oracle=person,session=f"s{person}-{rec}",site=person//2))
    order=np.random.default_rng(1802).permutation(len(data))
    result=pd.DataFrame(data).iloc[order].reset_index(drop=True)
    result["row"]=np.arange(len(result))
    return result

def historical(frame,group="Subject"):
    plans=[]
    constructors=[]
    class Probe:
        classes_=np.asarray([ORDER[i] for i in PERM])
        def __init__(self,**kwargs):
            constructors.append(1)
        def fit(self,X,y):
            self.seen=X[:,0].astype(int).tolist()
        def predict_proba(self,X):
            idx=X[:,0].astype(int).tolist()
            plans.append([self.seen,idx])
            return np.array([dist(i) for i in idx])[:,PERM]

    with patch.object(calibration,"RandomForestClassifier",Probe):
        out=calibration.generate_oof_probabilities(frame,["row"],"Stage",group,MODEL,CV)
    actual=out[list(calibration.OOF_PROB_COLUMNS)].to_numpy().tolist()
    declared=[dist(i) for i in range(len(frame))]
    check("AUD03-F02","full OOF probability matrix with permuted classifier output",declared,actual)
    check("AUD03-F02","predicted label order", [ORDER[i%5] for i in range(len(frame))],
          out.Predicted_Stage_Uncalibrated.tolist())
    check("AUD03-F02","canonical output and recording/epoch row order",
          frame[["subject_oracle","Recording","Epoch"]].to_numpy().tolist(),
          out[["Subject","Recording","Epoch"]].to_numpy().tolist())
    check("AUD03-F02","one classifier boundary per fold",CV["n_splits"],len(constructors))
    check("AUD03-F02","each row validated once",list(range(len(frame))),
          sorted(i for _,kept in plans for i in kept))
    counts=[]
    subjects=frame.subject_oracle.to_numpy()
    for train,test in plans:
        counts.append(len(set(subjects[train]) & set(subjects[test])))
    check("AUD03-F02","all folds disjoint by participant",[0]*CV["n_splits"],counts)
    nominal=frame.subject_oracle.to_numpy() if group=="Subject" else frame[group].to_numpy()
    direct=[[t.tolist(),v.tolist()] for t,v in StratifiedGroupKFold(**CV).split(
        frame[["row"]].to_numpy(),frame.Stage.to_numpy(),nominal)]
    check("AUD03-F02","full training and validation indices match independent sklearn invocation",
          True,direct==plans)
    return dict(validation_sizes=[len(v) for _,v in plans],
                index_plan_sha256=sha256(json.dumps(plans,separators=(",",":")).encode()).hexdigest())

def dist(i):
    return [.8 if j==i%5 else .05 for j in range(5)]

def subject_checks():
    valid=[0," 000 ",np.int32(2),np.float64(3),"04",8.]
    can=validation.validate_development_subjects(pd.DataFrame({"Subject":valid}),context="synthetic")
    check("AUD03-F01","canonical allowed representations",[0,0,2,3,4,8],can.tolist())
    reserved=constants.EXCLUDED_TEST_SUBJECTS[0]
    invalid=[
        ("reserved integer",reserved),("reserved padded text",f" 00{reserved} "),
        ("reserved float",float(reserved)),("reserved numpy scalar",np.int32(reserved)),
        ("unknown",101),("negative",-1),("boolean",False),("numpy bool",np.bool_(True)),
        ("fraction",3.1),("null",None),("nan",np.nan),("infinite",np.inf),
        ("signed string","+1"),("fractional string","1.0"),("non-ASCII digits","１"),
        ("scientific string","1e0"),("code prefix","SIM1"),("out-of-cohort padded","010"),
        ("byte string",b"1"),("timedelta",np.timedelta64(1,"D")),
    ]
    not_called=AssertionError("Reached boundary beyond validation")
    with patch.multiple(calibration,StratifiedGroupKFold=lambda **kw: (_ for _ in ()).throw(not_called),
                        LogisticRegression=lambda **kw: (_ for _ in ()).throw(not_called)):
        for name,value in invalid:
            data=pd.DataFrame({"Subject":pd.Series([value],dtype=object)})
            reject("AUD03-F01",f"OOF preflight {name}",calibration.generate_oof_probabilities,
                   data,["unavailable"],"Stage","Subject",MODEL,CV,contains="generate_oof_probabilities")
            reject("AUD03-F01",f"calibration preflight {name}",calibration.fit_calibrator,
                   data,list(calibration.OOF_PROB_COLUMNS),"Stage",contains="fit_calibrator")
        for label,frame in (("missing Subject",pd.DataFrame({"other":[0]})),
                            ("duplicate Subject",pd.DataFrame([[0,1]],columns=["Subject","Subject"])),
                            ("empty",pd.DataFrame({"Subject":[]}))):
            reject("AUD03-F01",label,calibration.generate_oof_probabilities,frame,["unavailable"],"Stage",
                   "Subject",MODEL,CV,contains="generate_oof_probabilities")
    # Accepted canonical forms reach validation of the next field, with no attempt to instantiate.
    with patch.object(calibration,"LogisticRegression",side_effect=not_called):
        reject("AUD03-F01","allowed forms pass cohort guard before probability column shape check",
               calibration.fit_calibrator,pd.DataFrame({"Subject":valid}),[],"Stage",contains="prob_columns")

def fault_plans():
    frame=fixture()
    subjects=frame.subject_oracle.to_numpy()
    raw=list(StratifiedGroupKFold(**CV).split(frame[["row"]],frame.Stage,subjects))
    t, v=raw[-1]
    cases=[
        ("late isolation failure",raw[:-1]+[(np.r_[t,v[0]],v)],"share a participant"),
        ("late duplicate validation row",raw[:-1]+[(t,np.r_[v,v[0]])],"fold indices"),
        ("late negative index",raw[:-1]+[(t,np.r_[v,-1])],"fold indices"),
        ("late outside index",raw[:-1]+[(t,np.r_[v,len(frame)])],"fold indices"),
        ("late float index",raw[:-1]+[(t,v.astype(float))],"fold indices"),
        ("missing validation row",raw[:-1]+[(t,v[1:])],"exactly once"),
        ("repeated held-out fold",raw[:-1]+[raw[0]],"exactly once"),
    ]
    for name,folds,reason in cases:
        class Splitter:
            def split(self,*a):
                yield from folds
        with patch.object(calibration,"StratifiedGroupKFold",return_value=Splitter()), patch.object(
            calibration,"RandomForestClassifier",side_effect=AssertionError("Reached classifier")
        ) as constructor:
            reject("AUD03-F02",name,calibration.generate_oof_probabilities,frame,["row"],"Stage","Subject",
                   MODEL,CV,contains=reason)
            check("AUD03-F02",name+" before first constructor",0,constructor.call_count)
    with patch.object(calibration,"StratifiedGroupKFold",side_effect=AssertionError("Reached splitter")) as split:
        reject("AUD03-F02","session grouping rejects before splitter",calibration.generate_oof_probabilities,
               frame,["row"],"Stage","session",MODEL,CV,contains="splits a participant")
        check("AUD03-F02","session grouping splitter calls",0,split.call_count)
    with patch.object(calibration,"RandomForestClassifier",return_value=type("Short",(),{
        "classes_":ORDER,"fit":lambda *a:None,"predict_proba":lambda self,x:np.asarray([dist(0)])
    })()):
        reject("AUD03-F02","incomplete held-out probability matrix",calibration.generate_oof_probabilities,
               frame,["row"],"Stage","Subject",MODEL,CV,contains="rows")

def stage_checks():
    arrays=([.9,.1],[.5,.5])
    for name,classes in (("duplicate",["Wake","Wake"]),("blank",["Wake"," "]),("nontext",["Wake",3]),
                         ("bare string","WA"),("missing",None),("matrix",np.array([["Wake","N1"]]))):
        reject("AUD02-F03",f"decoder rejects {name}",prediction.predict_stages_from_probabilities,
               arrays,classes)
    check("AUD02-F03","permutation and tie keep first declared class",["REM","REM"],
          prediction.predict_stages_from_probabilities(arrays,np.array(["REM","Wake"])))
    with patch.object(prediction,"load_model") as load:
        fake=load.return_value
        config=PipelineConfig(Path("unused-fixture"),("A",),("Wake","Wake"))
        reject("AUD02-F03","normal prediction rejects declared duplicates",prediction.run_prediction,
               pd.DataFrame({"A":[1.]}),config)
        check("AUD02-F03","declared duplicates blocked before predict_proba",0,fake.predict_proba.call_count)

def regressions():
    work=root.parent/"ht-p3-aud-r01"
    path="audit/ht-p3-aud-r01/verify.py"
    source=git(work,"show",f"{ORIGINAL}:{path}")
    assert sha256(source).hexdigest()=="f36a54a128ba7c27bf81bcfa7159a811ed09c59f0c02e7eccf55db95e6b81f69"
    entry=root/path
    ns={"__name__":"original_r01","__file__":str(entry)}
    exec(compile(source,str(entry),"exec"),ns)
    for group in ("log_loss_checks","ece_checks","reliability_checks","qc_checks"):
        ns[group]()
    # The old script expects the decoder defect only at the end of invalid_checks.
    try:
        ns["invalid_checks"]()
    except ValueError as e:
        if "class labels must be unique" not in str(e):
            raise
        ns["check"]("AUD02-F03","direct decoder rejects duplicate stage order",
                    "ValueError","ValueError")
    else:
        raise AssertionError("Expected controlled rejection was not received")
    CHECKS.extend(ns["CHECKS"])

plans={}
if args.mode=="regressions":
    assert sha==PIN
    regressions()
elif args.mode=="historical":
    plans["canonical"]=historical(fixture())
else:
    assert sha==PIN
    subject_checks()
    plans["canonical"]=historical(fixture())
    plans["mixed"]=historical(fixture(True))
    plans["coarser"]=historical(fixture(True),"site")
    check("AUD03-F02","mixed aliases and canonical integers produce same fold plan",
          plans["canonical"],plans["mixed"])
    fault_plans()
    stage_checks()
print(json.dumps(dict(revision=sha,mode=args.mode,plans=plans,checks=CHECKS,
                      passed=sum(x["passed"] for x in CHECKS),failed=sum(not x["passed"] for x in CHECKS)),
                 indent=2,ensure_ascii=False,allow_nan=False))
sys.exit(int(any(not row["passed"] for row in CHECKS)))
