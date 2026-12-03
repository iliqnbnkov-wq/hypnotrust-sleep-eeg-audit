"""Synthetic audits of the review engine, Workstation synchronization, and reporting."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import csv
from datetime import time
from hashlib import sha256
from io import BytesIO, StringIO
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import sleep
from unittest.mock import patch

import edfio
import numpy as np
from streamlit.testing.v1 import AppTest

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"src")]
from hypnotrust.studio import registry
from hypnotrust.studio.review_backend import ReviewBackend
from hypnotrust.studio.review_budget import ReviewBudget, duration_and_epochs, interval_union, select_budget
from hypnotrust.studio.review_engine import GroupPolicy, consolidate
from hypnotrust.studio.review_priority import prioritize_group, epoch_uncertainty
from hypnotrust.studio.review_store import review_mapping, saved_group_reviews

PIN="57815e9bccb35285ddc56d014b8327c0c5aa10ed"
ROWS=[]
TOL=1e-10

def check(name,expected,actual,*,finding=None,approx=False):
    same=math.isclose(expected,actual,rel_tol=TOL,abs_tol=TOL) if approx else expected==actual
    ROWS.append(dict(check=name,expected=expected,actual=actual,
                     status="PASS" if same else "FINDING" if finding else "UNEXPECTED",
                     finding=finding if not same else None,tolerance=TOL if approx else None))

def reject(name,reason,fn,*a,**kw):
    try:
        fn(*a,**kw)
    except ValueError as err:
        actual=str(err)
    else:
        actual="accepted"
    check(name,reason,actual)

def sample_record(reg, name, *, offset=0, minutes=2):
    fs=100
    n=minutes*60*fs
    t=np.arange(n)/fs
    x=20*np.cos(2*np.pi*10*t)+offset
    y=30*np.cos(2*np.pi*3*t)
    signals=[edfio.EdfSignal(values,fs,label=label,physical_dimension="uV",physical_range=(-300,300))
             for values,label in [(x,"EEG Fpz-Cz"),(y,"EEG Pz-Oz")]]
    out=BytesIO()
    annotations=[edfio.EdfAnnotation(0,30,"Sleep stage W"),edfio.EdfAnnotation(30,30,"Sleep stage 2")]
    edfio.Edf(signals,recording=edfio.Recording(),starttime=time(0,0),annotations=annotations).write(out)
    out.seek(0)
    participant=reg.register(name,"synthetic")
    rec=reg.recording(reg.import_recording(participant,"synthetic-audit.edf",out,"synthetic"))
    return rec

def event(start,end,channel=0,method="amplitude",score=100,limit=50):
    return dict(start=start,end=end,channel=channel,method=method,value=score,
                threshold={"limit":limit,"unit":"µV"},severity="review")

def quality_revision(reg,rec,events):
    return reg.save_analysis(rec["id"],"quality",{"channel_ids":[0,1]},
           {"window_count":len(events),"flag_count":len(events),"scan_start":0,"scan_end":rec["duration"],
            "features":[{"fixture_marker":"SYNTH-QC-PRIVATE-WINDOW"}]},events)

def engine(tmp):
    def item(name,a,b,ch=0,*,rec="fixture-1",part="SIM-A",category="signal_quality",stage="N2"):
        return dict(id=name,recording=rec,participant=part,category=category,
                    start=a,end=b,channel_index=ch,channel=f"EEG {ch}",stage_context=stage,
                    analysis="synthetic-revision",score=20,method="amplitude",threshold={"limit":10,"unit":"µV"})
    samples=[item("a",0,10),item("b",11,20),item("c",19,25,1),item("d",26,30),
             item("other_stage",14,18,stage="N3"),item("other_lane",14,18,category="stage_uncertainty"),
             item("other_rec",11,20,rec="fixture-2"),item("long",40,85),item("after_long",85,86),
             item("other_participant",11,20,part="SIM-B")]
    kinds={("fixture-1",0):"EEG",("fixture-1",1):"EEG"}
    opts=GroupPolicy(gap_s=2,max_duration_s=28)
    groups=consolidate(samples,opts,kinds)
    observed=sorted([sorted(g["evidence_ids"]) for g in groups])
    expected=sorted([["a","b","c"],["d"],["other_stage"],["other_lane"],["other_rec"],
                     ["long"],["after_long"],["other_participant"]])
    check("Bounded grouping: lane, stage, participant, recording, cross-channel overlap and span",expected,observed)
    check("Indivisible oversized evidence marked and isolated",["long"],
          [g["evidence_ids"][0] for g in groups if g["oversized"]])
    check("Evidence conservation",sorted(r["id"] for r in samples),
          sorted(i for g in groups for i in g["evidence_ids"]))
    for seed in range(5):
        shuffled=list(samples)
        random.Random(seed).shuffle(shuffled)
        check(f"Stable grouping on permutation {seed}",[g["id"] for g in groups],
              [g["id"] for g in consolidate(shuffled,opts,kinds)])
    reject("Duplicate original evidence refused","review_duplicate_evidence",consolidate,samples+[samples[0]])
    reject("Empty interval rejected","review_invalid_interval",consolidate,[item("bad",2,2)])
    reject("Invalid grouping gap rejected","review_invalid_policy",GroupPolicy,5,4)
    check("Cross-channel grouping switch retains individual EEG identities",True,
          all(len(g["channel_indices"])==1 for g in consolidate(samples,GroupPolicy(cross_eeg=False),kinds)))

    budget_groups=[
        dict(participant="SIM-A",recording="x",id="g1",start=0.,end=37.,evidence_ids=("a",)),
        dict(participant="SIM-A",recording="x",id="g2",start=25.,end=54.,evidence_ids=("b",)),
        dict(participant="SIM-A",recording="y",id="g3",start=0.,end=30.,evidence_ids=("c",)),
        dict(participant="SIM-A",recording="x",id="g4",start=52.,end=60.,evidence_ids=("d",)),
    ]
    chosen,summary=select_budget(budget_groups,ReviewBudget("minutes",1,"participant"))
    check("Minute budget uses marginal union; skips costly group and retains later group",
          ["g1","g2","g4"],[g["id"] for g in chosen])
    covered={i for g in chosen for i in range(math.ceil(g["start"]),math.ceil(g["end"]))}
    check("Covered time and fully/intersected epochs",[len(covered),2,2],
          [summary[k] for k in ("unique_seconds","unique_full_epochs","unique_intersecting_epochs")])
    check("Equal seconds in distinct recordings are not the same interval",[90.,3,3],
          list(duration_and_epochs(interval_union(budget_groups))))
    reject("Recording scope rejects mixed recordings","review_invalid_scope",
           select_budget,budget_groups,ReviewBudget("all",1))
    check("Percent rounds up and retains prefix",["g1","g2"],
          [g["id"] for g in select_budget(budget_groups,ReviewBudget("percent",26,"participant"))[0]])
    check("Uncertainty weighted over available terms",(.55*.6+.30*.8)/.85,
          epoch_uncertainty(.4,.8,None),approx=True)

    a=item("p",0,15,0,category="spectral_deviation")|{"score":20,"method":"delta","threshold":{"limit":5,"unit":"robust z"}}
    b=item("q",10,30,1,category="spectral_deviation")|{"score":-10,"method":"delta","threshold":{"limit":5,"unit":"robust z"}}
    g=consolidate([a,b],channel_kinds=kinds)[0]|{"quality":"flagged","eeg_comparable":True,
                                             "review_status":"artifact"}
    base=(.42*.75+.12*.5+.10*.5+.10)/(.42+.12+.10+.10)
    score=prioritize_group(g)["priority"]
    check("Priority transparent independent weighted score",100*base*.25*.80*.25,score["value"],approx=True)
    check("QC, disagreement and adjudication penalties",{"quality":.25,"conflict":.8,"review":.25},score["factors"])

    reg=registry.Registry(tmp/"engine")
    rec=sample_record(reg,"SIM-ENGINE")
    qa=quality_revision(reg,rec,[event(5,10),event(40,45),event(65,70)])
    backend=ReviewBackend(reg)
    ctx=backend.context(rec["id"])
    queue=backend.queue(ctx,ReviewBudget("all",1),limit=1)
    page2=backend.queue(ctx,ReviewBudget("all",1),offset=1,limit=1)
    check("Pagination retains whole budget selection",queue["selection"],page2["selection"])
    check("Pagination returns distinct groups",True,queue["groups"][0]["id"]!=page2["groups"][0]["id"])
    gid=queue["groups"][0]["id"]
    gp=backend.group(ctx,gid)["group"]
    check("Pinned original evidence keys and revision",True,all(row["analysis"]==qa for row in gp["evidence"]))
    first=backend.decide(ctx,gid,"interesting",expected_revision=None,notes="generated note",
                         require_current_evidence=True)
    def race(status):
        try:
            return backend.decide(ctx,gid,status,expected_revision=first,require_current_evidence=True)
        except ValueError as ex:
            return str(ex)
    with ThreadPoolExecutor(max_workers=2) as pool:
        result=list(pool.map(race,["artifact","further"]))
    check("Concurrent stale revision comparison: one save and one controlled conflict",
          ["saved","review_conflict"],sorted(("saved" if isinstance(x,int) else x for x in result),reverse=True))
    history=backend.group(ctx,gid)["history"]
    check("Append-only history and original earlier note",[2,"interesting","generated note"],
          [len(history),history[-1]["status"],history[-1]["notes"]])
    replacement=consolidate(gp["evidence"],GroupPolicy(gap_s=1))
    mapping=review_mapping(replacement,saved_group_reviews(reg,rec["id"]))
    check("Policy change maps same evidence without copying adjudication",
          ["review_exact_membership","unreviewed"],
          [mapping[replacement[0]["id"]][0]["mapping"],replacement[0]["review_status"]])
    quality_revision(reg,rec,[event(12,13)])
    reject("Old evidence context blocks guarded decision","review_context_stale",backend.decide,
           ctx,gid,"further",expected_revision=history[0]["id"],require_current_evidence=True)

def ux(tmp):
    reg=registry.Registry(tmp/"ux")
    a=sample_record(reg,"SIM-UX-A")
    b=sample_record(reg,"SIM-UX-B",offset=3)
    qa=quality_revision(reg,a,[event(17.23,21.73,1),event(44,48,0)])
    prefix="ht007_"+a["id"]
    lab="lab_"+a["id"]
    code=f"""
from pathlib import Path
from unittest.mock import patch
import streamlit as st
from hypnotrust.studio.ux import app
st.session_state.setdefault("active_recording", {a["id"]!r})
with patch.object(app, "default_root", return_value=Path({str(reg.root)!r})):
    app.main()
"""
    at=AppTest.from_string(code,default_timeout=45).run()
    def good(name):
        if at.exception:
            raise RuntimeError(f"{name}: {type(at.exception[0]).__name__}")
        check(name,True,True)
    def state():
        return dict(at.session_state.filtered_state)
    at.button(key="nav_findings").click().run()
    good("Actual Workstation routes to Findings with explicit synthetic registry")
    at.selectbox(key=prefix+"_lane").select("technical").run()
    good("Technical review lane renders")
    evidence=state()["ux_selected_evidence"]
    gid=evidence["id"]
    check("Selected technical group binds to active recording",True,
          evidence["recording"]==a["id"] and evidence["group_review"])
    at.selectbox(key=prefix+"_lane").select("respiratory").run()
    good("Empty respiratory lane renders")
    stale=state().get("ux_selected_evidence")
    check("Empty lane has no previous selected group in evidence panel",False,
          bool(stale and stale.get("id")==gid),finding="AUD05-F01")
    check("Empty lane suppresses previous group Lab action",False,
          any(button.key==f"ev_panel_jump_{gid}" for button in at.button),finding="AUD05-F01")
    at.selectbox(key=prefix+"_lane").select("technical").run()
    evidence=state()["ux_selected_evidence"]
    s,e=float(evidence["start"]),float(evidence["end"])
    channel=evidence["channel_index"]
    at.button(key="ht007_open_lab").click().run()
    good("Open Lab action routes to real Lab")
    st=state()
    check("Findings to Lab preserves recording, channel, group and fractional time",True,
          st["studio_page"]=="lab" and st["ux_selected_evidence"]["id"]==evidence["id"] and
          st[lab+"_channels"][0]==channel and st[lab+"_start"]==s)
    # Check the graph frame, not just session state.
    plots=[json.loads(c.proto.spec) for c in at.get("plotly_chart")]
    shapes=[shape for pl in plots for shape in pl["layout"].get("shapes",[])]
    check("Lab chart has interval geometry for selected event",True,
          any(shape.get("x0")==s and shape.get("x1")==e for shape in shapes))
    at.button(key="ht007_return_group").click().run()
    good("Return to Findings action runs")
    check("Return restores same group",True,state()["ux_selected_evidence"]["id"]==evidence["id"])
    at.button(key="ht007_open_report").click().run()
    good("Selected review opens scoped report")
    snap=state()["ht007_report_"+a["id"]]
    check("Report snapshot keeps current evidence revision and selected group",True,
          snap.selection["revisions"]["quality"]==qa and evidence["id"] in snap.selection["selected_ids"])
    check("Report initially uses selected-only scope","review_selected_only",
          at.radio(key=f"ht007_report_scope_{a['id']}_True").value)
    old=reg.latest(a["id"])["quality"]["id"]
    quality_revision(reg,a,[event(24,28,1)])
    at.run()
    good("Report rerenders after a changed evidence revision")
    check("Stale report snapshot stays pinned but download controls are suppressed",True,
          old==snap.selection["revisions"]["quality"] and bool(at.warning) and
          not any(getattr(x,"key",None) in {"ux_rep_dl_json","ux_rep_dl_pdf"} for x in at.get("download_button")))
    at.selectbox(key="active_recording").select(b["id"]).run()
    good("Second recording report renders independently")
    check("Recording switch invalidates old evidence and restores full report scope",True,
          state().get("ux_selected_evidence") is None and
          at.radio(key=f"ht007_report_scope_{b['id']}_False").value=="review_full_evidence")
    at.button(key="nav_lab").click().run()
    good("Second recording Lab route has no first-recording interval")
    check("New recording starts its own Lab timeline",0.0,state()["lab_"+b["id"]+"_start"])
    at.selectbox(key="active_recording").select(a["id"]).run()
    good("Switching back to first recording Lab renders")
    check("Returning recording retains its window",s,state()[lab+"_start"])

def reports(tmp):
    reg=registry.Registry(tmp/"reports")
    rec=sample_record(reg,"SIM-REPORT")
    revision=quality_revision(reg,rec,[event(5,10,score=300),event(45,50,score=65)])
    api=ReviewBackend(reg)
    context=api.context(rec["id"])
    sel=api.queue(context,ReviewBudget("count",1))["selection"]
    selected=sel["selected_ids"][0]
    group=api.group(context,selected)["group"]
    selection_ids=list(group["evidence_ids"])
    snapshots={}
    for lang in ("bg","en"):
        for format in ("json","csv","html"):
            a=api.report(context,format,lang,selection=sel)
            b=api.report(context,format,lang,selection=sel)
            check(f"Stable snapshot {format}/{lang} byte-identical on repeated export",True,a==b)
            snapshots[format,lang]=a
        obj=json.loads(snapshots["json",lang])
        check(f"JSON {lang} same digest, provenance and evidence selection",True,
              obj["recording"]["digest"]==rec["digest"] and obj["review"]["source_revisions"]["quality"]==revision
              and [x["id"] for x in obj["findings"]]==selection_ids and obj["review"]["selected_groups"]==1)
        check(f"JSON {lang} excludes raw QC window payload",False,
              b"SYNTH-QC-PRIVATE-WINDOW" in snapshots["json",lang])
        table=list(csv.reader(StringIO(snapshots["csv",lang].decode("utf-8-sig"))))
        check(f"CSV {lang} contains the selected original evidence identifier",True,
              all(any(x in row for row in table) for x in selection_ids))
        check(f"HTML {lang} uses valid framing and recording participant",True,
              snapshots["html",lang].startswith(b"<!doctype html>")
              and rec["participant"].encode() in snapshots["html",lang])
    full=json.loads(api.report(context,"json","en"))
    check("Full evidence report versus scoped original IDs",[2,1],
          [len(full["findings"]),len(selection_ids)])
    other=deepcopy(sel)
    other["revisions"]["quality"]="unavailable-revision"
    reject("Report rejects different evidence revision","review_selection_stale",
           api.report,context,"json","en",selection=other)
    pdf=api.report(context,"pdf","en",selection=sel)
    sleep(1.10)
    again=api.report(context,"pdf","en",selection=sel)
    check("PDF signature and end marker",True,pdf.startswith(b"%PDF-") and pdf.rstrip().endswith(b"%%EOF"))
    time_tag=rb"/CreationDate \(D:[^\r\n)]*\)"
    tag=lambda blob:re.search(time_tag,blob).group().decode("ascii") if re.search(time_tag,blob) else None
    check("PDF bytes stable under same snapshot and wall-clock change",True,pdf==again,finding="AUD06-F02")
    check("PDF time-dependent metadata differs",True,tag(pdf)!=tag(again))
    check("PDF bytes converge after masking time-dependent creation date",True,
          re.sub(time_tag,b"/CreationDate (fixed)",pdf)==re.sub(time_tag,b"/CreationDate (fixed)",again))
    # Render one representative first page if Poppler is installed; all outputs remain temporary.
    info=shutil.which("pdfinfo")
    raster=shutil.which("pdftoppm")
    if info and raster:
        file=tmp/"fixture-report.pdf"
        file.write_bytes(pdf)
        commands=[subprocess.run([info,file],capture_output=True,check=False),
                  subprocess.run([raster,"-f","1","-l","1","-r","72","-png","-singlefile",file,tmp/"fixture"],
                                 capture_output=True,check=False)]
        check("Poppler parse and representative render",[0,0],[p.returncode for p in commands])
        from PIL import Image, ImageChops
        with Image.open(tmp/"fixture.png") as im:
            used=ImageChops.difference(im.convert("RGB"),Image.new("RGB",im.size,"white")).getbbox()
            check("Representative PDF page has visible content within boundaries",True,
                  used is not None and 0<used[0]<used[2]<im.width and 0<used[1]<used[3]<im.height)
    else:
        ROWS.append(dict(check="Poppler representative render",status="SKIPPED",expected="available",actual=None,
                         finding=None,tolerance=None))
    api.decide(context,selected,"interesting",notes="generated review",expected_revision=None,
               require_current_evidence=True)
    after=json.loads(api.report(context,"json","en",selection=sel))
    before=json.loads(snapshots["json","en"])
    check("Selected evidence preserved after new adjudication",True,
          [x["id"] for x in after["findings"]]==[x["id"] for x in before["findings"]])
    check("Report snapshot documents review state independently of later adjudication","unreviewed",
          after["review"]["groups"][0]["review_status"],finding="AUD06-F01")
    check("Preview and export use the same live adjudication status","interesting",
          api.prepare_report(context,selection=sel)["review"]["groups"][0]["review_status"])

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit",choices=("04","05","06"),required=True)
    args=parser.parse_args()
    revision=subprocess.check_output(["git","-C",ROOT,"rev-parse","HEAD"],text=True).strip()
    if revision!=PIN:
        assert subprocess.check_output(["git","-C",ROOT,"rev-parse","HEAD^1"],text=True).strip()==PIN
        assert all(p.startswith("audit/") for p in subprocess.check_output(
            ["git","-C",ROOT,"diff","--name-only",PIN,revision],text=True).splitlines())
    with TemporaryDirectory(prefix="ht-aud-04-06-") as directory, patch.object(
        registry,"default_root",side_effect=AssertionError("default registry forbidden")
    ):
        os.environ.update(_MNE_FAKE_HOME_DIR=directory,MNE_DONTWRITE_HOME="true",
                          MPLCONFIGDIR=str(Path(directory)/"mpl"),MPLBACKEND="Agg")
        {"04":engine,"05":ux,"06":reports}[args.audit](Path(directory))
    n={s:sum(r["status"]==s for r in ROWS) for s in ("PASS","FINDING","UNEXPECTED","SKIPPED")}
    print(json.dumps(dict(revision=PIN,audit=args.audit,count=n,checks=ROWS),
                     indent=2,ensure_ascii=False,allow_nan=False))
    return 2 if n["UNEXPECTED"] else int(bool(n["FINDING"]))

if __name__=="__main__":
    raise SystemExit(main())
