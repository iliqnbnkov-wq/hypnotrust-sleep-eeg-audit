"""Independent, synthetic-only checks for the HT-P3-AUD-02 release checkpoint."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import platform
from statistics import mean
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import warnings

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from core import metrics, prediction, review_queue, uncertainty_adapter
from core.types import PipelineConfig
from hypnotrust import calibration, constants, uncertainty
from hypnotrust.studio import reliability, review_experiment

BASE = "7c7bfbb7a8b8a276c70e724e31e5191cc0596af4"
ORDER = ("Wake", "N1", "N2", "N3", "REM")
TOL = 1e-12
CHECKS = []
P = [
    [.80, .05, .05, .05, .05], [.10, .55, .20, .10, .05], [.10, .60, .20, .05, .05],
    [.05, .05, .10, .75, .05], [.10, .10, .10, .10, .60], [.15, .10, .45, .20, .10],
    [.20, .20, .20, .20, .20],
]
TRUTH = [0, 1, 2, 3, 4, 0, 4]
PRED = [0, 1, 1, 3, 4, 2, 0]
PERMUTATION = (4, 2, 0, 3, 1)

def plain(value):
    if isinstance(value, np.ndarray):
        return [plain(v) for v in value.tolist()]
    if isinstance(value, (np.generic,)):
        return plain(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, list):
        return [plain(v) for v in value]
    if isinstance(value, dict):
        return {key: plain(v) for key, v in value.items()}
    return value

def equal(expected, actual):
    if isinstance(expected, list):
        return isinstance(actual, list) and len(expected) == len(actual) and all(
            equal(x, y) for x, y in zip(expected, actual)
        )
    if isinstance(expected, dict):
        return isinstance(actual, dict) and expected.keys() == actual.keys() and all(
            equal(expected[k], actual[k]) for k in expected
        )
    if isinstance(expected, (float, int)) and not isinstance(expected, bool):
        return isinstance(actual, (float, int)) and not isinstance(actual, bool) and math.isclose(
            expected, actual, rel_tol=TOL, abs_tol=TOL
        )
    return expected == actual

def check(name, expected, actual, finding=None):
    expected, actual = plain(expected), plain(actual)
    same = equal(expected, actual)
    CHECKS.append({"check": name, "status": "PASS" if same else "DEFECT" if finding else "UNEXPECTED",
                   "expected": expected, "actual": actual, "abs_tol": TOL, "rel_tol": TOL,
                   "finding": None if same else finding})

def reject(name, fn, *args, finding=None, **kwargs):
    try:
        fn(*args, **kwargs)
    except ValueError:
        actual = "ValueError"
    except (IndexError, TypeError) as error:
        actual = type(error).__name__
    else:
        actual = "accepted"
    check(name, "ValueError", actual, finding)

def string_labels(indices):
    return [ORDER[index] for index in indices]

def argmax(row):
    return max(range(len(row)), key=row.__getitem__)

def classification_reference(true, pred):
    n = len(true)
    pairs = Counter(zip(true, pred))
    actual, predicted = Counter(true), Counter(pred)
    cm = [[pairs[i, j] for j in range(len(ORDER))] for i in range(len(ORDER))]
    per_stage = []
    for i, stage in enumerate(ORDER):
        tp, n_annotated, n_predicted = pairs[i, i], actual[i], predicted[i]
        per_stage.append(dict(stage=stage, support=n_annotated, predicted=n_predicted,
                              precision=tp/n_predicted if n_predicted else None,
                              recall=tp/n_annotated if n_annotated else None,
                              f1=2*tp/(n_annotated+n_predicted) if n_annotated+n_predicted else 0))
    diagonal = sum(pairs[i, i] for i in range(len(ORDER)))
    chance_n = sum(actual[i] * predicted[i] for i in range(len(ORDER)))
    return dict(accuracy=diagonal/n, balanced_accuracy=mean(r["recall"] for r in per_stage if r["support"]),
                macro_f1=mean(r["f1"] for r in per_stage),
                weighted_f1=sum(r["f1"]*r["support"] for r in per_stage)/n,
                kappa=(diagonal*n-chance_n)/(n*n-chance_n) if chance_n != n*n else None,
                confusion=cm, per_stage=per_stage)

def scores_reference(truth, matrix, floor=1e-15):
    return {
        "brier": mean(sum((p-float(i==y))**2 for i, p in enumerate(row)) for y, row in zip(truth, matrix)),
        "log_loss": mean(-math.log(max(floor, row[y])) for y, row in zip(truth, matrix)),
    }

def confidence_bins(truth, pred, confidence, edges, left_closed):
    counts, gaps = [], []
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        if left_closed:
            items = [(y==p, c) for y,p,c in zip(truth,pred,confidence)
                     if lo <= c < hi or i == len(edges)-2 and c == hi]
        else:
            items = [(y==p, c) for y,p,c in zip(truth,pred,confidence) if lo < c <= hi or i==0 and c==lo]
        counts.append(len(items))
        gaps.append(abs(sum(ok-c for ok,c in items)))
    return counts, sum(gaps)/len(truth)

def core_checks():
    true, pred = string_labels(TRUTH), string_labels(PRED)
    conf = [max(row) for row in P]
    expected, expected_scores = classification_reference(TRUTH, PRED), scores_reference(TRUTH, P)
    check("Frozen class order", list(ORDER), list(constants.STAGE_ORDER))
    got = metrics.compute_metrics_if_available(true, pred, P, list(ORDER))
    for k in ("accuracy","balanced_accuracy","macro_f1","weighted_f1","cohen_kappa"):
        check(f"Application scoring: {k}", expected["kappa" if k=="cohen_kappa" else k], got[k])
    check("Application scoring: Brier", expected_scores["brier"], got["brier_score"])
    check("Application scoring: log loss on frozen unsorted probability columns",
          expected_scores["log_loss"], got["log_loss"], "F01")
    perm = sorted(range(5), key=ORDER.__getitem__)
    check("Application log loss matches when labels and columns happen to be alphabetical",
          expected_scores["log_loss"], metrics.compute_metrics_if_available(true, pred,
              [[r[i] for i in perm] for r in P], [ORDER[i] for i in perm])["log_loss"])
    perfect = np.eye(5)
    check("Perfect classification: core log loss", 0.0, metrics.compute_metrics_if_available(
          list(ORDER), list(ORDER), perfect, list(ORDER))["log_loss"], "F01")
    check("Maximum-confidence ECE in core: right-closed bins",
          confidence_bins(TRUTH,PRED,conf,list(np.linspace(0,1,11)),False)[1], got["ece"])
    frame = metrics.build_confusion_matrix_df(true,pred,list(ORDER))
    check("Confusion matrix: counts are rows truth and columns predictions", expected["confusion"], frame.to_numpy())
    check("Confusion matrix: labels", [[f"true_{s}" for s in ORDER],[f"pred_{s}" for s in ORDER]],
          [list(frame.index),list(frame.columns)])
    stage = metrics.build_per_stage_metrics_df(true,pred,list(ORDER))
    check("Core per-stage F1", [r["f1"] for r in expected["per_stage"]], stage["f1"].tolist())
    check("Core per-stage support", [r["support"] for r in expected["per_stage"]], stage["support"].tolist())
    check("Core per-stage undefined precision represented as zero",
          [r["precision"] or 0 for r in expected["per_stage"]], stage["precision"].tolist())
    check("Core per-stage recall", [r["recall"] or 0 for r in expected["per_stage"]], stage["recall"].tolist())
    error_pairs=metrics.build_top_error_pairs_df(true,pred)
    counted=Counter((y,p) for y,p in zip(true,pred) if y!=p)
    check("Core top error pairs", sorted([y,p,n] for (y,p),n in counted.items()),
          sorted(error_pairs.values.tolist()))
    reject("No reference: core accuracy/proper scores prohibited", metrics.compute_metrics_if_available,
           None,pred,P,list(ORDER))
    reject("No reference: core selective metric prohibited",metrics.build_selective_prediction_curve_df,None,pred,conf)
    reject("Unknown true label: core scoring rejected",metrics.compute_metrics_if_available,
           ["NA"]+true[1:],pred,P,list(ORDER))
    for bad in (0,-1):
        reject(f"Core ECE invalid bin count {bad}", metrics.compute_expected_calibration_error,
               true,pred,P,list(ORDER),n_bins=bad,finding="F03")
    reject("Core Brier invalid finite probabilities",
           metrics.compute_brier_score_multiclass,true[:1],pred[:1],[[1.2,-.2,0,0,0]],list(ORDER),finding="F03")
    check("Core Brier invalid-input result (evidence only)", .08,metrics.compute_brier_score_multiclass(
          true[:1],pred[:1],[[1.2,-.2,0,0,0]],list(ORDER)))
    reject("Core ECE invalid nonfinite probability",
           metrics.compute_expected_calibration_error,true[:1],pred[:1],[[math.nan,.5,.5,0,0]],list(ORDER),finding="F03")
    check("Core ECE nonfinite-input result (evidence only)", 0.0,metrics.compute_expected_calibration_error(
          true[:1],pred[:1],[[math.nan,.5,.5,0,0]],list(ORDER)))
    config=PipelineConfig(Path("unused-synthetic-model"),("A","B"),ORDER)
    x=pd.DataFrame({"B":[2,4,6,8,10,12,14], "A":[1,3,5,7,9,11,13], "extra":[0]*7})

    class FixedPredictor:
        classes_=np.asarray([ORDER[i] for i in PERMUTATION])
        def predict_proba(self, inputs):
            check("Prediction entry: feature order",["A","B"],list(inputs.columns))
            return np.asarray(P)[:,PERMUTATION]

    with patch.object(prediction,"load_model",return_value=FixedPredictor()):
        ordered, labels=prediction.run_prediction(x, config)
    check("Prediction entry: restore frozen class order",P,ordered)
    check("Prediction entry: deterministic first-class argmax tie",pred,labels)
    reject("Prediction entry: missing classifier classes",prediction.predict_probabilities,
           SimpleNamespace(predict_proba=lambda x: np.asarray(P), classes_=["Wake","N1","N2","N3","NA"]),
           x,config)
    reject("Prediction entry: sums alone do not validate distribution",prediction.predict_probabilities,
           SimpleNamespace(predict_proba=lambda x: [[1.2,-.2,0,0,0]]*len(x), classes_=ORDER),
           x,config,finding="F03")
    df=uncertainty_adapter.compute_uncertainty_dataframe(ordered,labels,config)
    check("Uncertainty adapter: maximum probability",conf,df["confidence"].tolist())
    check("Uncertainty adapter: normalized predictive entropy",[entropy(r,1e-12) for r in P],df["entropy"].tolist())
    check("Uncertainty adapter: margin",[sorted(r)[-1]-sorted(r)[-2] for r in P],df["margin"].tolist())
    queue=review_queue.build_review_queue(df,labels,.30)
    check("Review queue: ceil and no reference needed",3,queue.n_review)
    check("Review queue: lower confidence chosen first",[6,5,1],list(queue.review_table["epoch"]))
    check("Review queue: threshold is max reviewed",.55,queue.confidence_threshold)
    check("Review queue: no reference column",False,"true_stage" in queue.review_table)
    check("Review queue: zero and all boundaries",[0,len(P)],
          [review_queue.build_review_queue(df,labels,f).n_review for f in (0,1)])
    point=metrics.build_selective_prediction_curve_df(true,pred,conf,(.30,)).iloc[0]
    check("Core selective rounding retains nearest two",[.30,2,5],[point["coverage"],point["n_retained"],point["n_reviewed"]])
    check("Core actual retained coverage derived from counts",2/7,point["n_retained"]/len(P))

def entropy(row, floor=None, normalize=True):
    terms = [max(floor,p) for p in row] if floor else [p for p in row if p]
    h = -sum(p*math.log(p) for p in terms)
    return h/math.log(len(row)) if normalize else h

def calibrated_checks():
    true,pred,conf=string_labels(TRUTH),string_labels(PRED),[max(r) for r in P]
    for matrix, label in ((P,"canonical"),([[r[i] for i in PERMUTATION] for r in P],"permuted")):
        classes=ORDER if label=="canonical" else [ORDER[i] for i in PERMUTATION]
        expected=scores_reference(TRUTH,P)
        check(f"Research {label}: Brier",expected["brier"],uncertainty.multiclass_brier_score(true,matrix,classes))
        check(f"Research {label}: log loss",expected["log_loss"],uncertainty.multiclass_log_loss(true,matrix,classes))
    check("Brier: certain but wholly wrong",2.0,uncertainty.multiclass_brier_score(["N1"],[[1,0,0,0,0]],ORDER))
    check("Brier: uniform five-way distribution",.8,uncertainty.multiclass_brier_score(["REM"],[[.2]*5],ORDER))
    check("Log loss: true probability zero reaches floor",-math.log(1e-15),
          uncertainty.multiclass_log_loss(["N1"],[[1,0,0,0,0]],ORDER))
    check("Research entropy: endpoints and raw log base",[0,math.log(5)],
          uncertainty.predictive_entropy([[1,0,0,0,0],[.2]*5],normalize=False))
    check("Research entropy: normalized",[entropy(r) for r in P],uncertainty.predictive_entropy(P))
    check("Research uncertainty: label order and uniform tie",pred,
          uncertainty.build_uncertainty_dataframe(P,ORDER)["Predicted_Class"].tolist())
    for name,p in (("bad shape",[1,0]),("NaN",[[math.nan,0]]),("infinite",[[math.inf,0]]),
                   ("bad sum",[[.4,.4]]),("out of range",[[1.2,-.2]]),("empty",np.empty((0,5)))):
        reject(f"Research matrix: reject {name}",uncertainty.validate_probability_matrix,p)
    reject("Research proper score: duplicate class",uncertainty.multiclass_log_loss,["Wake"],[P[0]],
           ["Wake","N1","N2","N3","N3"])
    reject("Research proper score: unknown label",uncertainty.multiclass_brier_score,["NA"],[P[0]],ORDER)
    edges=list(np.linspace(0,1,11))
    expected_counts,ece=confidence_bins(TRUTH,PRED,conf,edges,True)
    table=uncertainty.calibration_table(true,pred,conf)
    check("Research bin counts including empty bins",expected_counts,table["Count"].tolist())
    check("Research ECE",ece,uncertainty.expected_calibration_error(true,pred,conf))
    check("Research empty bin gap explicitly unavailable",True,bool(table[table.Count==0].Calibration_Gap.isna().all()))
    t=[0,1,0,0]; pred_i=[0,0,0,0]; cs=[.4,.41,1.,.2]
    pm=[[c]+[(1-c)/4]*4 for c in cs]
    # The .2 case is explicitly the canonical first-class tie.
    for left,label in ((True,"left"),(False,"right")):
        count,val=confidence_bins(t,pred_i,cs,edges,left)
        if left:
            check("ECE boundary: left-closed bin counts",count,uncertainty.calibration_table(t,pred_i,cs).Count.tolist())
            check("ECE boundary: left-closed ECE",val,uncertainty.expected_calibration_error(t,pred_i,cs))
        else:
            check("ECE boundary: right-closed ECE",val,metrics.compute_expected_calibration_error(
                  string_labels(t),string_labels(pred_i),pm,list(ORDER)))
    reject("Research ECE invalid bin count",uncertainty.expected_calibration_error,t,pred_i,cs,number_of_bins=0)
    declared_edges=[i/10 for i in range(11)]
    declared_counts,declared_ece=confidence_bins(TRUTH,PRED,conf,declared_edges,True)
    check("Research ECE: decimal boundary convention shared with Studio",declared_ece,
          uncertainty.expected_calibration_error(true,pred,conf), "F05")
    check("Research ECE: .60 goes into declared [0.6, 0.7) bin",declared_counts,
          uncertainty.calibration_table(true,pred,conf).Count.tolist(), "F05")
    reject("Research selective invalid confidence",uncertainty.selective_performance_curve,[0],[0],[math.nan])
    selective=uncertainty.selective_performance_curve(true,pred,conf,coverages=(.30,1.0)).to_dict("records")
    ranked=sorted(range(len(P)),key=lambda i:(-conf[i],i))
    for point in selective:
        n=math.ceil(point["Requested_Coverage"]*len(P))
        kept=ranked[:n]
        acc=mean(TRUTH[i]==PRED[i] for i in kept)
        check(f"Research selective at {point['Requested_Coverage']}: realized coverage and scores",
              [n/len(P),n,len(P)-n,min(conf[i] for i in kept),acc,1-acc,mean(conf[i] for i in kept)],
              [point[k] for k in ("Actual_Coverage","Retained_Count","Rejected_Count","Confidence_Threshold",
                                  "Accuracy","Risk","Mean_Confidence")])
    tied=uncertainty.selective_performance_curve([0,1,0],[0,0,0],[.5,.5,.5],coverages=(.25,.5))
    check("Research ties: preserve input order inside fixed quota",[1,.5],tied.Accuracy.tolist())
    check("Research tie cutoff is not a standalone inclusion rule",[.5,.5],tied.Confidence_Threshold.tolist())

    W=[[.2,0,0,0,0],[0,.8,0,0,0],[0,0,1.1,0,0],[0,0,0,.7,0],[0,0,0,0,1.3]]
    b=[-.1,.1,.3,0,-.2]
    classifier=LogisticRegression()
    classifier.classes_=np.arange(5)
    classifier.coef_=np.asarray(W)
    classifier.intercept_=np.asarray(b)
    classifier.n_features_in_=5
    raw=P+[[1,0,0,0,0]]
    def transform(r):
        logs=[math.log(max(1e-7,x)) for x in r]
        logits=[sum(w*x for w,x in zip(wr,logs))+bi for wr,bi in zip(W,b)]
        weights=[math.exp(t-max(logits)) for t in logits]
        return [t/sum(weights) for t in weights]
    independent=[transform(r) for r in raw]
    mapped=calibration.apply_calibrator(classifier,np.asarray(raw))
    check("Calibration inference: clipped log, linear logits and stable softmax",independent,mapped)
    reject("Calibration inference: permuted integer classes rejected",calibration.apply_calibrator,
           SimpleNamespace(classes_=[1,0,2,3,4]),P)
    reject("Calibration inference: out-of-range calibrator output rejected",calibration.apply_calibrator,
           SimpleNamespace(classes_=np.arange(5),predict_proba=lambda x: np.asarray([[1.2,-.2,0,0,0]]*len(x))),
           P,finding="F03")
    comparison=calibration.compute_calibration_comparison(TRUTH,np.asarray(P),mapped[:-1],ORDER,coverages=(.30,1.0))
    labels_mapped=[argmax(r) for r in independent[:-1]]
    check("Calibration comparison: label switches",sum(a!=b for a,b in zip(PRED,labels_mapped)),
          comparison["n_labels_changed"])
    for label, prob, preds in (("uncalibrated",P,PRED),("calibrated",independent[:-1],labels_mapped)):
        scores=scores_reference(TRUTH,prob)
        ref=classification_reference(TRUTH,preds)
        stored=comparison[label]
        cs=[max(r) for r in prob]
        check(f"Calibration comparison {label}: ECE",confidence_bins(TRUTH,preds,cs,edges,True)[1],stored["ece"])
        check(f"Calibration comparison {label}: Brier",scores["brier"],stored["brier_score"])
        check(f"Calibration comparison {label}: log loss",scores["log_loss"],stored["log_loss"])
        for k in ("macro_f1","accuracy","kappa"):
            check(f"Calibration comparison {label}: {k}",ref[k],stored[k])
        for correct,tag in ((True,"correct"),(False,"incorrect")):
            indices=[i for i in range(len(TRUTH)) if (TRUTH[i]==preds[i])==correct]
            check(f"Calibration comparison {label}: conditional confidence ({tag})",
                  mean(cs[i] for i in indices),stored["mean_confidence_"+tag])
            check(f"Calibration comparison {label}: conditional entropy ({tag})",
                  mean(entropy(prob[i]) for i in indices),stored["mean_entropy_"+tag])
    subset=[0,0]
    before=np.array([P[0],P[0]])
    after=np.array([P[0],P[1]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        warnings.simplefilter("ignore",UserWarning)
        comp=calibration.compute_calibration_comparison(subset,before,after,ORDER)
    check("Calibration comparison restricted sample: macro-F1 uses same five labels in both variants",
          [.2,2/15],[comp["uncalibrated"]["macro_f1"],comp["calibrated"]["macro_f1"]],"F02")
    check("Calibration all-correct subset: error-only mean unavailable","nan",comp["uncalibrated"]["mean_confidence_incorrect"])
    check("Calibration single-class exact agreement: kappa undefined","nan",comp["uncalibrated"]["kappa"])

def export_variant(items, perm=tuple(range(5))):
    return {"stage_order":[ORDER[i] for i in perm],
            "epochs":[{"start":t,"stage":ORDER[argmax(p)],"review":review} for t,p,review in items],
            "probabilities":[[p[i] for i in perm] for _,p,_ in items],
            "review_fraction":.20}

def studio_checks():
    ref=[{"start":t,"stage":label} for t,label in
         ((0,"Wake"),(30,"N1"),(60,"NA"),(90,"N2"),(150,"REM"))]
    raw=export_variant([(0,P[0],False),(30,P[1],True),(60,P[2],False),(90,P[3],False),(120,P[4],False)])
    alt=export_variant([(0,P[0],False),(30,P[2],False),(60,P[3],False),(120,P[4],True)],PERMUTATION)
    aligned,counts=reliability.match_epochs(ref,{"v2":raw,"v3b":alt})
    check("Studio matching: known reference on intersection and attrition counts",
          dict(reference_epochs=5,matched=2,unknown_reference=1,known_without_both_predictions=2,
               v2_without_reference=1,v3b_without_reference=1),counts)
    check("Studio matching: reorder probabilities to frozen layout",[P[0],P[2]],[r["p"] for r in aligned["v3b"]])
    check("Studio matching: preserve pre-match review allocation",[False,True],[r["review"] for r in aligned["v2"]])
    reject("Studio matching: duplicate reference time",reliability.match_epochs,
           ref+[ref[0]],{"v2":raw,"v3b":alt})
    reject("Studio matching: repeated class name",reliability.match_epochs,ref,
           {"v2":raw|{"stage_order":["Wake","N1","N2","N3","N3"]},"v3b":alt})
    reject("Studio matching: undeclared probability column",reliability.match_epochs,ref,
           {"v2":raw|{"probabilities":[r+[.9] for r in raw["probabilities"]]},"v3b":alt},finding="F04")
    reject("Studio matching: short probability row has semantic rejection",reliability.match_epochs,ref,
           {"v2":raw|{"probabilities":[r[:-1] for r in raw["probabilities"]]},"v3b":alt},finding="F04")
    mismatch=raw|{"epochs":[raw["epochs"][0]|{"stage":"REM"}]+raw["epochs"][1:]}
    reject("Studio matching: frozen argmax label mismatch",reliability.match_epochs,ref,
           {"v2":mismatch,"v3b":alt},finding="F04")
    bad_aligned,_=reliability.match_epochs(ref,{"v2":mismatch,"v3b":alt})
    bad=reliability.evaluate(bad_aligned["v2"],"v2",curve=True)
    check("Studio mismatch contamination (evidence only): top point risk and ECE",
          [0.,.25],[bad["risk_coverage"][0]["risk"],bad["ece"]])
    reject("Studio matching: invalid declared probability value",reliability.match_epochs,ref,
           {"v2":raw|{"probabilities":[[1.2,-.2,0,0,0]]+raw["probabilities"][1:]},"v3b":alt})
    reviews=[False,False,True,False,False,True,True]
    rows=[dict(start=i*30,true=y,predicted=p,p=prob,review=r)
          for i,(y,p,prob,r) in enumerate(zip(TRUTH,PRED,P,reviews))]
    for view in reliability.VIEWS:
        m=reliability.evaluate(rows,view,curve=True)
        kept=[i for i in range(len(P)) if view=="v2" or not reviews[i]]
        chosen=kept if view=="v3" else list(range(len(P)))
        y=[TRUTH[i] for i in chosen]
        pred=[PRED[i] for i in chosen]
        prob=[P[i] for i in chosen]
        scores=scores_reference(y,prob)
        cls=classification_reference(y,pred)
        for k in ("accuracy","macro_f1","kappa","per_stage","confusion"):
            check(f"Studio {view}: {k}",cls[k],m[k])
        for k in ("brier","log_loss"):
            check(f"Studio {view}: {k}",scores[k],m[k])
        conf=[max(r) for r in prob]
        check(f"Studio {view}: ECE on declared decimal intervals",
              confidence_bins(y,pred,conf,[i/10 for i in range(11)],True)[1],m["ece"])
        check(f"Studio {view}: score subset and policy coverage",
              [len(P),len(chosen),len(P)-len(kept),len(kept)/len(P),mean(TRUTH[i]==PRED[i] for i in kept)],
              [m[k] for k in ("matched","scored","reviewed","coverage","selective_accuracy")])
        total_errors=sum(y!=p for y,p in zip(TRUTH,PRED))
        captured=sum(TRUTH[i]!=PRED[i] for i in range(len(P)) if i not in kept)
        check(f"Studio {view}: review captures, count and rate",[total_errors,captured,captured/total_errors],
              [m[k] for k in ("total_errors","captured_errors","review_error_capture")])
        index=sorted(range(len(P)),key=lambda i:(-max(P[i]),i))
        expected=[dict(retained=k,coverage=k/len(P),risk=sum(TRUTH[i]!=PRED[i] for i in index[:k])/k)
                  for k in range(1,len(P)+1)]
        check(f"Studio {view}: risk–coverage all matched, stable ties",expected,m["risk_coverage"])
    empty=reliability.evaluate([],"v3")
    check("Studio empty sample: absent coverage, scores and captured-error rate",[None]*6,
          [empty[k] for k in ("accuracy","macro_f1","kappa","ece","coverage","review_error_capture")])
    single=reliability.evaluate([dict(true=0,predicted=0,p=[1,0,0,0,0],review=True)],"v3b")
    check("Studio all reviewed and no errors: undefined metrics",[None,None,None],
          [single[k] for k in ("kappa","selective_accuracy","review_error_capture")])
    check("Studio all reviewed: v3 uses empty scoring subset",
          0,reliability.evaluate([dict(true=0,predicted=0,p=[1,0,0,0,0],review=True)],"v3")["scored"])

def aggregation_checks():
    def positive(y):
        return [.75 if i==y else .0625 for i in range(5)]

    nights=[SimpleNamespace(key=f"fixture-{i}",participant=person,night=ordinal)
            for i,(person,ordinal) in enumerate((("SIM-A",1),("SIM-A",2),("SIM-B",1),("SIM-C",1)))]
    specs=[([0],[0],[False],[0]),([0],[0],[True],[0]),([0]*6,[1]*6,[True,True,False,False,False,False],[0,1,1,1,1,1])]
    records=[dict(source_key=night.key,id=f"sim-{i}",digest="synthetic-tag") for i,night in enumerate(nights[:3])]
    truth_by_rec={}
    analyses={}
    statuses=[]
    for rec,(truth,pred,review,alternate) in zip(records,specs):
        name=rec["id"]
        truth_by_rec[name]={"epochs":[{"start":i*30,"stage":ORDER[y]} for i,y in enumerate(truth)],
                            "digest":"synthetic-tag"}
        variants={}
        for key,preds in (("v2",pred),("v3b",alternate)):
            variants[key]=export_variant([(i*30,positive(y),r) for i,(y,r) in enumerate(zip(preds,review))])
        analyses[name]={"id":name,"result":{"variants":variants},"settings":{"staging":{"fixture":True}}}
        statuses.append({"recording":name,"state":"complete","summary":{"analyses":{"staging":name}}})
    reg=SimpleNamespace(recordings=lambda: records,analysis=analyses.get)
    with TemporaryDirectory(prefix="ht-p3-aud-02-") as tmp, (
        patch.object(reliability,"DEVELOPMENT_NIGHTS",nights)
    ), patch.object(reliability,"approved_night",return_value=True), patch.object(
        reliability,"approved_path",return_value=None
    ), patch.object(reliability,"NightJobs",return_value=SimpleNamespace(status=lambda:statuses)), patch.object(
        reliability,"verified_annotations",side_effect=lambda r,rec:truth_by_rec[rec["id"]]
    ), patch.object(reliability,"default_root",side_effect=AssertionError("default registry forbidden")):
        out=Path(tmp)/"synthetic-output"
        result=reliability.run(reg,out)
        stored=json.loads((out/"reliability.json").read_text(encoding="utf-8"))
        provenance=json.loads((out/"reliability_provenance.json").read_text(encoding="utf-8"))
        with (out/"reliability_by_participant.csv").open(newline="",encoding="utf-8-sig") as file:
            table=list(csv.DictReader(file))
        with (out/"risk_coverage.csv").open(newline="",encoding="utf-8-sig") as file:
            curve=list(csv.DictReader(file))
        check("Studio actual export: summary and JSON agree",result["variants"],stored["variants"])
        check("Studio actual export: attrition and denominators",[3,2,8,1],
              [result[k] for k in ("recordings","participants","matched_epochs","excluded_recordings")])
        check("Studio actual export: missing synthetic fixture preserved with reason",["recording_missing"],
              [r["reason"] for r in provenance["excluded"]])
        check("Studio actual export: participant A combines two recordings",[2,1.],
              [int(table[0]["matched"]),float(table[0]["accuracy"])])
        individual=[float(r["accuracy"]) for r in table if r["variant"]=="v2"]
        check("Aggregation: epoch-pooled vs participant-unweighted accuracy",[.25,.5],
              [result["variants"]["v2"]["accuracy"],mean(individual)])
        individual_ece=[(int(r["scored"]),float(r["ece"])) for r in table if r["variant"]=="v2"]
        check("Aggregation: pooled ECE can differ from epoch-weighted participant ECE",[.5,.625],
              [result["variants"]["v2"]["ece"],sum(n*e for n,e in individual_ece)/8])
        check("Aggregation: v3 score/coverage vs v3b score/coverage",
              [[5,5/8,1/5],[8,5/8,3/8]],
              [[result["variants"][v][k] for k in ("scored","coverage","accuracy")] for v in ("v3","v3b")])
        check("Aggregation: v3 review catches only original v2 errors",[2,6,1/3],
              [result["variants"]["v3"][k] for k in ("captured_errors","total_errors","review_error_capture")])
        check("Aggregation: exported risk curve row count",3*8,len(curve))
        check("Aggregation: all-tie v2 at first and last coverage",[[.125,0.],[1.,.75]],
              [[float(curve[i]["coverage"]),float(curve[i]["risk"])] for i in (0,7)])
    r=review_experiment.error_metrics(10,4,3,2)
    check("Review experiment: error capture and retained risk",[2,2,.5,90,.3,.7,5/7,2/7],
          [r[k] for k in ("reviewed_errors","errors_remaining","error_capture","unique_seconds",
                          "review_coverage","retained_coverage","retained_accuracy","retained_risk")])
    check("Review experiment: no retained denominator/no initial errors",[None,None],
          [review_experiment.error_metrics(4,0,4,0)[k] for k in ("retained_accuracy","error_capture")])
    rrows=[dict(participant="SIM-A" if i<2 else "SIM-B",night=1,recording="fixture",
                start=30*i,error=i in {1,4,6},confidence=c,entropy=.5,margin=.1)
           for i,c in enumerate([.85,.30,.80,.70,.40,.65,.50])]
    budgets,people,curve=review_experiment.compare_epochs(rrows)
    point=next(r for r in budgets if r["approach"]=="confidence" and r["kind"]=="percent" and r["amount"]==20)
    check("Review experiment: globally matched count budget rounds up", [2,2,2/3,1/5],
          [point[k] for k in ("reviewed_epochs","reviewed_errors","error_capture","retained_risk")])
    people_at=[r for r in people if r["approach"]=="confidence" and r["kind"]=="percent" and r["amount"]==20]
    check("Review experiment: participant counts sum to pooled counts",
          [2,2,7], [sum(r[k] for r in people_at) for k in ("reviewed_epochs","reviewed_errors","eligible_epochs")])
    random=[r for r in budgets if r["approach"].startswith("random_") and r["kind"]=="percent" and r["amount"]==20]
    values=[r["error_capture"] for r in random]
    midpoint=mean(values)
    rand=review_experiment._random_ranges(random)[0]
    check("Review experiment: five fixed seeds descriptive mean/SD/range",
          [5,midpoint,math.sqrt(mean((v-midpoint)**2 for v in values)),min(values),max(values)],
          [rand[k] for k in ("trials","error_capture_mean","error_capture_sd","error_capture_min","error_capture_max")])
    check("Review experiment: random seed and tie chronology invariant to source permutation",True,
          review_experiment.compare_epochs(list(reversed(rrows)))==(budgets,people,curve))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("core","calibration","studio","all"),default="all")
    args=parser.parse_args()
    stages=(("core",core_checks),("calibration",calibrated_checks),
            ("studio",studio_checks),("studio",aggregation_checks))
    for stage,fn in stages:
        if args.stage in (stage,"all"):
            try:
                fn()
            except Exception:
                import traceback
                CHECKS.append(dict(check=fn.__name__,status="UNEXPECTED",error=traceback.format_exc()))
    count={s:sum(r["status"]==s for r in CHECKS) for s in ("PASS","DEFECT","UNEXPECTED")}
    print(json.dumps(dict(base=BASE,stage=args.stage,count=count,
                          environment=dict(python=platform.python_version(),numpy=np.__version__,
                                           pandas=pd.__version__,sklearn=sklearn.__version__),
                          checks=CHECKS),indent=2,ensure_ascii=False,allow_nan=False))
    return 2 if count["UNEXPECTED"] else int(count["DEFECT"]>0)

if __name__=="__main__":
    raise SystemExit(main())
