"""Exercise Workstation filter, revision, navigation, and recording state independently."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"src")]
from streamlit.testing.v1 import AppTest
from hypnotrust.studio import registry
from hypnotrust.studio.review_backend import ReviewBackend

PIN="1a488903c5221df657d09857e137d98fb7ce2c4a"
BASE="15ba58889ad2d005d80139e3a6259d994fafd841"
AUDIT="audit/ht-p3-aud-04-06/run_synthetic.py"
source=subprocess.check_output(["git","-C",ROOT.parent/"ht-p3-aud-04-06","show",f"{BASE}:{AUDIT}"])
assert sha256(source).hexdigest()=="77df5693692d11d6c86fbf7a994ad214ff653e6704cf88d5f6bf2fcf2e3e682f"
entry=ROOT/AUDIT
fixture={"__name__":"audit_fixture","__file__":str(entry)}
exec(compile(source,str(entry),"exec"),fixture)
CHECK=[]

def check(name,condition):
    CHECK.append(dict(check=name,expected=True,actual=bool(condition)))
    if not condition:
        raise AssertionError(name)

def main(tmp):
    reg=registry.Registry(tmp/"store")
    a=fixture["sample_record"](reg,"SIM-STATE-A")
    b=fixture["sample_record"](reg,"SIM-STATE-B",offset=3)
    rid=a["id"]
    event=fixture["event"]
    quality=fixture["quality_revision"]
    start=quality(reg,a,[event(17.23,21.73,1),event(45,50)])
    # Nonempty unrelated lane, in addition to the empty respiratory case.
    dev=event(65,70,0,"deviation_relative_delta",4.0,2.0)
    dev["threshold"]={"limit":2,"unit":"robust z"}
    reg.save_analysis(rid,"deviations",{"channel_ids":[0]}, {"flag_count":1},[dev])
    code=f"""
from pathlib import Path
from unittest.mock import patch
import streamlit as st
from hypnotrust.studio.ux import app
st.session_state.setdefault("active_recording", {rid!r})
with patch.object(app,"default_root",return_value=Path({str(reg.root)!r})):
    app.main()
"""
    at=AppTest.from_string(code,default_timeout=45).run()
    def state():
        check("app session rendered without exceptions",not at.exception)
        return dict(at.session_state.filtered_state)
    prefix="ht007_"+rid
    at.button(key="nav_findings").click().run()
    at.selectbox(key=prefix+"_lane").select("technical").run()
    selected=state()["ux_selected_evidence"]
    gid=selected["id"]
    check("technical group carries exact recording and evidence revisions",
          selected["recording"]==rid and selected["evidence_revisions"]["quality"]==start)
    at.selectbox(key=prefix+"_lane").select("respiratory").run()
    check("empty lane clears selected group",state().get("ux_selected_evidence") is None)
    check("empty lane removes old action",not any(x.key==f"ev_panel_jump_{gid}" for x in at.button))
    at.selectbox(key=prefix+"_lane").select("deviation").run()
    check("nonempty unrelated lane selects only member of that lane",state()["ux_selected_evidence"]["id"]!=gid)
    at.selectbox(key=prefix+"_lane").select("technical").run()
    chosen=state()["ux_selected_evidence"]
    at.button(key="ht007_open_lab").click().run()
    check("navigation Lab retains exact group and fractional coordinates",
          state()["ux_selected_evidence"]["id"]==chosen["id"] and
          state()["lab_"+rid+"_start"]==chosen["start"])
    at.button(key="ht007_return_group").click().run()
    check("return to Findings retains valid selected group",state()["ux_selected_evidence"]["id"]==chosen["id"])
    at.button(key="ht007_open_report").click().run()
    snap=state()[prefix+"_report"] if prefix+"_report" in state() else state()["ht007_report_"+rid]
    check("Findings to Report keeps group and freezes evidence",
          chosen["id"] in snap.selection["selected_ids"] and snap.context["evidence_revisions"]["quality"]==start)
    at.button(key="ht007_report_back").click().run()
    check("return from Report keeps valid group",state()["ux_selected_evidence"]["id"]==chosen["id"])
    at.button(key="ht007_open_lab").click().run()
    new=quality(reg,a,[event(27.5,31.25,1)])
    at.run()
    check("revision change clears old Lab selection and old return action",
          state().get("ux_selected_evidence") is None and not any(x.key=="ht007_return_group" for x in at.button))
    at.button(key="nav_report").click().run()
    check("out-of-date immutable snapshot remains available with a warning",
          bool(at.warning) and bool(at.get("download_button")))
    key=f"ht007_report_version_{rid}_review_selected_only"
    at.radio(key=key).set_value("current_review").run()
    check("out-of-date selected current report blocks export",
          bool(at.warning) and not at.get("download_button"))
    at.button(key="nav_findings").click().run()
    current=state()["ux_selected_evidence"]
    check("Findings selects only new evidence review group",
          current["evidence_revisions"]["quality"]==new and current["id"]!=chosen["id"])
    at.selectbox(key="active_recording").select(b["id"]).run()
    check("recording change removes previous selection",state().get("ux_selected_evidence") is None)
    at.button(key="nav_report").click().run()
    check("second recording opens report without first recording snapshot",
          at.radio(key=f"ht007_report_scope_{b['id']}_False").value=="review_full_evidence")
    with patch.object(registry,"default_root",side_effect=AssertionError("default registry forbidden")):
        old=ReviewBackend(reg).prepare_report(snap.context,snapshot=snap)
    check("old snapshot still projects old synthetic revision",
          old["report_provenance"]["mode"]=="immutable_snapshot" and
          old["report_provenance"]["evidence_revisions"]["quality"]==start)
    print(json.dumps(dict(revision=PIN,checks=CHECK,passed=len(CHECK)),ensure_ascii=False,indent=2))
if __name__=="__main__":
    import os
    with TemporaryDirectory(prefix="ht-r03-ux-state-") as raw:
        os.environ.update(_MNE_FAKE_HOME_DIR=raw,MPLCONFIGDIR=str(Path(raw)/"mpl"),MPLBACKEND="Agg")
        main(Path(raw))
