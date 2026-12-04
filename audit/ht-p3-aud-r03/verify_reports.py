"""Audit R03 frozen/current report contracts and verify export restoration offline."""
from __future__ import annotations

import argparse
from copy import deepcopy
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
from time import sleep
from unittest.mock import patch

import edfio
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"src")]
from hypnotrust.studio import registry
from hypnotrust.studio.report import render_report
from hypnotrust.studio.review_backend import ReviewBackend
from hypnotrust.studio.review_budget import ReviewBudget

PIN="1a488903c5221df657d09857e137d98fb7ce2c4a"
CHECKS=[]

def check(name,expected,actual,*,finding=None):
    matched=expected==actual
    CHECKS.append(dict(check=name,expected=expected,actual=actual,
                       status="PASS" if matched else "FINDING" if finding else "UNEXPECTED",
                       finding=finding if not matched else None))

def reject(name,reason,operation,*a,**kw):
    try:
        operation(*a,**kw)
    except ValueError as ex:
        check(name,reason,str(ex))
    else:
        check(name,reason,"accepted")

def fixture(reg,name,variant=0):
    fs=100
    t=np.arange(80*fs)/fs
    x=(34+variant)*np.sin(2*np.pi*10*t)
    signals=[edfio.EdfSignal(x,fs,label="EEG Fpz-Cz",physical_dimension="uV",physical_range=(-300,300)),
             edfio.EdfSignal(x/2,fs,label="EEG Pz-Oz",physical_dimension="uV",physical_range=(-300,300))]
    ann=[edfio.EdfAnnotation(0,30,"Sleep stage W"),edfio.EdfAnnotation(30,30,"Sleep stage 2")]
    buf=BytesIO()
    edfio.Edf(signals,starttime=time(0,0),annotations=ann).write(buf)
    buf.seek(0)
    return reg.import_recording(reg.register(name,"synthetic"),"synthetic-r03.edf",buf,"synthetic")

def revision(reg,rid,t0):
    cfg={"channel_ids":[0,1],"coverage":{"scan_start":0,"scan_end":80}}
    event=dict(channel=0,start=t0,end=t0+5,method="amplitude",value=90.,
               threshold={"limit":50.,"unit":"µV"},severity="review")
    return reg.save_analysis(rid,"quality",cfg,{"scan_start":0,"scan_end":80,"flag_count":1,"window_count":16},[event])

def archive_document(export):
    document=deepcopy(export)
    for k in ("language","limitations","review_actions"):
        document.pop(k,None)
    for item in document["findings"]:
        item.pop("explanation",None)
    return document

def computed_id(document):
    document=deepcopy(document)
    document["report_provenance"].pop("report_id")
    return sha256(json.dumps(document,ensure_ascii=False,allow_nan=False,
                             sort_keys=True,separators=(",",":")).encode()).hexdigest()

def audit(tmp):
    reg=registry.Registry(tmp/"db")
    rid=fixture(reg,"SIM-ARCHIVE")
    other=fixture(reg,"SIM-OTHER-R03",1)
    base=revision(reg,rid,10)
    r=ReviewBackend(reg)
    ctx=r.context(rid)
    sel=r.queue(ctx,ReviewBudget("count",1))["selection"]
    gid=sel["selected_ids"][0]
    evt=reg.events(base)[0]["id"]
    reg.review(evt,"artifact","synthetic original-v1")
    group1=r.decide(ctx,gid,"interesting",expected_revision=None,notes="synthetic group-v1",require_current_evidence=True)
    snap=r.capture_report(ctx,selection=sel)
    prepared=r.prepare_report(ctx,snapshot=snap)
    manifest=prepared["report_provenance"]
    check("Frozen provenance records current decision cutoff and selected group revision",
          [group1,group1],[manifest["decision_revision_cutoff"],manifest["decision_revisions"][gid]])
    check("Frozen provenance records original event decision revision",
          reg.events(base)[0]["review_revision"],manifest["event_decision_revisions"][evt])
    check("Frozen provenance tracks evidence, analysis, recording hash and metric version",
          True,manifest["evidence_revisions"]["quality"]==base and manifest["analysis_revisions"]["quality"]==base
          and manifest["recording_sha256"]==ctx["recording_sha256"] and
          {"grouping","prioritization"}<=manifest["metric_definitions"].keys())
    check("Canonical independent SHA-256 matches frozen content",manifest["report_id"],computed_id(prepared))
    mutated=r.prepare_report(ctx,snapshot=snap)
    mutated["review"]["groups"][0]["review_status"]="artifact"
    mutated_context=snap.context
    mutated_context["participant"]="SIM-COPY"
    mutable_selection=snap.selection
    mutable_selection["selected_ids"].clear()
    check("Copies cannot mutate snapshot, its context or selection",True,
          r.prepare_report(ctx,snapshot=snap)==prepared and snap.context==ctx and
          snap.selection==json.loads(json.dumps(sel)))
    rej1=r.context(other)
    reject("Foreign recording context rejected for frozen report","report_snapshot_context_mismatch",
           r.prepare_report,rej1,snapshot=snap)
    reject("Frozen report rejects combining independent selection","report_snapshot_context_mismatch",
           r.prepare_report,ctx,snapshot=snap,selection=sel)
    before={(fmt,lang):r.report(ctx,fmt,lang,snapshot=snap,reproducible_pdf=True)
            for lang in ("bg","en") for fmt in ("json","csv","html","pdf")}
    r.decide(ctx,gid,"artifact",expected_revision=group1,notes="synthetic group-v2",require_current_evidence=True)
    reg.review(evt,"variation","synthetic original-v2")
    live=r.prepare_report(ctx,selection=sel)
    live_m=live["report_provenance"]
    check("Current report visibly differs in mode, group decision and original event revision",
          True,live_m["mode"]=="current_review" and manifest["mode"]=="immutable_snapshot"
          and live_m["report_id"]!=manifest["report_id"] and live_m["decision_revisions"][gid]>group1
          and live_m["event_decision_revisions"][evt]>manifest["event_decision_revisions"][evt])
    check("Current content identity independently recomputes",live_m["report_id"],computed_id(live))
    check("Current adjudication stays current within the same evidence context",
          "artifact",live["review"]["groups"][0]["review_status"])
    for lang in ("bg","en"):
        for fmt in ("json","csv","html","pdf"):
            data=r.report(ctx,fmt,lang,selection=sel,reproducible_pdf=True)
            check(f"Current {fmt}/{lang} omits old frozen identity",True,
                  (manifest["report_id"].encode() not in data and live_m["report_id"].encode() in data)
                  if fmt!="pdf" else data!=before[fmt,lang])
    new=revision(reg,rid,20)
    newer=r.context(rid)
    check("Revision actually advanced",True,new!=base and ctx!=newer)
    reject("Old live evidence context refuses new revision","review_context_stale",r.prepare_report,ctx,selection=sel)
    reject("Old selection refused with a new live context","review_selection_stale",r.prepare_report,newer,selection=sel)
    reject("Old snapshot refused under new context","report_snapshot_context_mismatch",r.prepare_report,newer,snapshot=snap)
    # Test that rendering needs no access to the data-store object.
    fail_backend=ReviewBackend(object())
    for (fmt,lang),original in before.items():
        check(f"Frozen {fmt}/{lang} byte-identical after decisions and new evidence; no registry access",
              True,fail_backend.report(ctx,fmt,lang,snapshot=snap,reproducible_pdf=True)==original)
    archive_path=tmp/"archive.json"
    apk=json.loads(before["json","en"])
    archive_path.write_bytes(before["json","en"])
    restored=archive_document(apk)
    check("JSON archive projection restores exact prepared document",True,restored==prepared)
    check("JSON archive content identifier validates independently",manifest["report_id"],computed_id(restored))
    for lang in ("en","bg"):
        for fmt in ("json","csv","html"):
            check(f"Archive {fmt}/{lang} restores exact bytes with no registry",True,
                  render_report(restored,fmt,lang)==before[fmt,lang])
    for seed,epoch in (("19","1"),("311","1777777777")):
        env=os.environ.copy()
        env.update(PYTHONHASHSEED=seed,SOURCE_DATE_EPOCH=epoch,
                   MPLCONFIGDIR=str(tmp/f"mpl-{seed}"))
        for lang in ("en","bg"):
            out=tmp/f"{seed}-{lang}.pdf"
            process=subprocess.run([sys.executable,"-B",__file__,"--render-archive",archive_path,lang,out],
                                   cwd=ROOT,env=env,capture_output=True,check=True)
            actual=out.read_bytes()
            check(f"Separate process seed {seed}, PDF/{lang} same digest",True,actual==before["pdf",lang])
            check(f"PDF/{lang}, seed {seed} no volatile dates",True,
                  b"/CreationDate" not in actual and b"/ModDate" not in actual)
    a=render_report(restored,"pdf","en")
    sleep(1.05)
    b=render_report(restored,"pdf","en")
    date=rb"/CreationDate \(D:[^\r\n)]*\)"
    check("Ordinary PDF retains changing UTC generation time",True,
          bool(re.search(date,a) and re.search(date,b) and re.search(date,a).group()!=re.search(date,b).group()
          and b"Z" in re.search(date,b).group()))
    # The export archive is straightforward to restore, but the public renderer does
    # not attest to the integrity of a supplied prepared document.
    damaged=deepcopy(restored)
    damaged["recording"]["duration"]+=30
    issued=json.loads(render_report(damaged,"json","en"))
    check("Modified archived content cannot render under previous content identifier",
          True,issued["report_provenance"]["report_id"]!=manifest["report_id"],finding="R03-F01")
    check("Independent check detects changed body despite preserved manifest",
          True,computed_id(damaged)!=manifest["report_id"])

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render-archive",nargs=3,metavar=("INPUT","LANG","OUTPUT"))
    opts=parser.parse_args()
    if opts.render_archive:
        source,lang,dest=opts.render_archive
        document=archive_document(json.loads(Path(source).read_text(encoding="utf-8")))
        assert computed_id(document)==document["report_provenance"]["report_id"]
        Path(dest).write_bytes(render_report(document,"pdf",lang,reproducible_pdf=True))
        return 0
    with TemporaryDirectory(prefix="ht-r03-snap-") as raw, patch.object(
        registry,"default_root",side_effect=AssertionError("default registry forbidden")
    ):
        tmp=Path(raw)
        os.environ.update(_MNE_FAKE_HOME_DIR=raw,MNE_DONTWRITE_HOME="true",
                          MPLCONFIGDIR=str(tmp/"mpl"),MPLBACKEND="Agg")
        audit(tmp)
    counts={s:sum(r["status"]==s for r in CHECKS) for s in ("PASS","FINDING","UNEXPECTED")}
    print(json.dumps(dict(revision=PIN,count=counts,checks=CHECKS),indent=2,ensure_ascii=False))
    return 2 if counts["UNEXPECTED"] else int(counts["FINDING"]>0)
if __name__=="__main__":
    raise SystemExit(main())
