"""Independent R04 synthetic baseline compatibility and archive acceptance checks."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import time
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import edfio
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
BASE="1a488903c5221df657d09857e137d98fb7ce2c4a"
BASE_AUDIT="3ab8ac236ba93c572689865b31ae80b245b6b563"
PIN="45de6e9ff1324ffafd0eca5f584ce55584983f06"
FORMATS=("json","csv","html","pdf")
LANGUAGES=("bg","en")
CHECKS=[]

def encode_tree(value):
    """Independent recursive canonical encoding; stdlib serializer only encodes scalars."""
    if isinstance(value,dict):
        return "{"+",".join(encode_tree(k)+":"+encode_tree(value[k]) for k in sorted(value))+"}"
    if isinstance(value,(list,tuple)):
        return "["+",".join(map(encode_tree,value))+"]"
    return json.dumps(value,ensure_ascii=False,allow_nan=False)

def independent_id(prepared):
    document=deepcopy(prepared)
    document["report_provenance"].pop("report_id",None)
    return sha256(encode_tree(document).encode("utf-8")).hexdigest()

def from_export(value):
    """Independent projection from presentation JSON to canonical document."""
    prepared={k:deepcopy(v) for k,v in value.items() if k not in ("language","limitations","review_actions")}
    for row in prepared["findings"]:
        row.pop("explanation",None)
    return prepared

def check(name,expected,actual,*,finding=None):
    status="PASS" if expected==actual else "FINDING" if finding else "UNEXPECTED"
    CHECKS.append(dict(check=name,expected=expected,actual=actual,status=status,
                       finding=finding if status=="FINDING" else None))

def observe(fn,*args,**kwargs):
    try:
        fn(*args,**kwargs)
    except Exception as error:
        return type(error).__name__+":"+str(error) if isinstance(error,ValueError) else type(error).__name__
    return "accepted"

def deny(name,reason,fn,*args,finding=None,**kwargs):
    check(name,"ReportIntegrityError:"+reason,observe(fn,*args,**kwargs),finding=finding)

def git(path,*args):
    return subprocess.check_output(["git","-C",path,*args],text=True).strip()

def environment(tmp,seed="17",epoch="800000000"):
    return os.environ | {"_MNE_FAKE_HOME_DIR":str(tmp),"MNE_DONTWRITE_HOME":"true","MPLBACKEND":"Agg",
                         "MPLCONFIGDIR":str(tmp/f"mpl-{seed}"),"PYTHONHASHSEED":seed,
                         "SOURCE_DATE_EPOCH":epoch,"PYTHONIOENCODING":"utf-8",
                         "GIT_NO_LAZY_FETCH":"1"}

def import_root(path):
    sys.path[:0]=[str(path),str(path/"src")]

def capture_baseline(tmp,base):
    import_root(base)
    assert git(base,"rev-parse","HEAD")==BASE_AUDIT and git(base,"rev-parse","HEAD^1")==BASE
    assert not git(base,"status","--porcelain")
    from hypnotrust.studio import registry
    from hypnotrust.studio.review_backend import ReviewBackend
    from hypnotrust.studio.review_budget import ReviewBudget

    with patch.object(registry,"default_root",side_effect=AssertionError("default registry forbidden")):
        reg=registry.Registry(tmp/"store")
        person=reg.register("SIM-R04","synthetic")
        fs=128
        t=np.arange(80*fs)/fs
        x=24*np.cos(2*np.pi*7*t)+11*np.cos(2*np.pi*12*t)
        edf=edfio.Edf([edfio.EdfSignal(x,fs,label="EEG Synthetic",physical_dimension="uV",
                                     physical_range=(-128.,128.))],
                      starttime=time(0,0),annotations=[edfio.EdfAnnotation(0,30,"Sleep stage 2")])
        stream=BytesIO()
        edf.write(stream)
        stream.seek(0)
        rid=reg.import_recording(person,"r04-generated.edf",stream,"synthetic")
        qa=reg.save_analysis(rid,"quality",{"channel_ids":[0]},
                               {"window_count":16,"flag_count":1,"scan_start":0,"scan_end":80},
                               [dict(channel=0,start=11.125,end=16.125,method="amplitude",value=22.75,
                                     threshold={"limit":20.,"unit":"µV"},severity="review")])
        backend=ReviewBackend(reg)
        ctx=backend.context(rid)
        selection=backend.queue(ctx,ReviewBudget("count",1))["selection"]
        evt=reg.events(qa)[0]["id"]
        gid=selection["selected_ids"][0]
        reg.review(evt,"artifact","Синтетична бележка — първа")
        backend.decide(ctx,gid,"interesting",expected_revision=None,notes="Синтетично решение — първо",
                       require_current_evidence=True)
        frozen=backend.capture_report(ctx,selection=selection)
        for mode,kwargs in (("immutable_snapshot",{"snapshot":frozen}),("current_review",{"selection":selection})):
            for lang in LANGUAGES:
                for fmt in FORMATS:
                    value=backend.report(ctx,fmt,lang,**kwargs,reproducible_pdf=True)
                    (tmp/f"{mode}-{lang}.{fmt}").write_bytes(value)
        # Reproduce the original stale identity using this independent fixture as well.
        original=json.loads((tmp/"immutable_snapshot-bg.json").read_bytes())
        prepared=from_export(original)
        prepared["recording"]["duration"]+=5
        from hypnotrust.studio.report import render_report
        exported=json.loads(render_report(prepared,"json","bg"))
        baseline=dict(stale_identifier_retained=original["report_provenance"]["report_id"]==
                      exported["report_provenance"]["report_id"],canonical_identifier_changed=
                      independent_id(prepared)!=original["report_provenance"]["report_id"])
        (tmp/"baseline-probe.json").write_text(json.dumps(baseline),encoding="utf-8")

def parse_tests(prepared,archive,trust):
    from hypnotrust.studio.report import render_report,json_report,findings_csv,html_report,with_report_provenance
    from hypnotrust.studio.report_figures import pdf_report
    from hypnotrust.studio.report_integrity import load_report_archive,verify_report_integrity
    exporters={"json":json_report,"csv":findings_csv,"html":html_report,"pdf":pdf_report}

    def as_json(d):
        return json.dumps(d,ensure_ascii=False,allow_nan=False)

    check("Prepared valid document accepts uppercase independently trusted hash",trust,
          verify_report_integrity(prepared,expected_report_id=trust.upper()))
    check("UTF-8 BOM binary archive accepted",True,
          load_report_archive(b"\xef\xbb\xbf"+archive,expected_report_id=trust)==prepared)
    check("Unicode string archive accepted",True,
          load_report_archive(archive.decode("utf-8"),expected_report_id=trust)==prepared)
    noise=json.loads(archive)
    noise["language"]="other"
    noise["limitations"]="presentation only"
    noise["review_actions"]=["presentation only"]
    noise["findings"][0]["explanation"]="presentation only"
    check("Only localization projection is stripped",True,
          load_report_archive(as_json(noise),expected_report_id=trust)==prepared)
    cases=(
        ("measurement",lambda d:d["findings"][0].update(value=77.75)),
        ("group decision",lambda d:d["review"]["groups"][0].update(review_status="unresolved")),
        ("original decision",lambda d:d["findings"][0].update(review_status="expert")),
        ("provenance revision",lambda d:d["report_provenance"]["decision_revisions"].update(
            {d["review"]["groups"][0]["id"]:8192})),
        ("scientific limitation",lambda d:d["findings"][0].update(limitations="changed-canonical-content")),
        ("embedded identifier",lambda d:d["report_provenance"].update(report_id="b"*64)),
    )
    for name,edit in cases:
        damaged=deepcopy(prepared)
        edit(damaged)
        deny(f"{name}: parser rejects stale or replaced ID","report_integrity_mismatch",load_report_archive,as_json(damaged))
        for fmt in FORMATS:
            deny(f"{name}: {fmt} dispatcher rejects","report_integrity_mismatch",render_report,damaged,fmt,"bg")
            deny(f"{name}: {fmt} direct export rejects","report_integrity_mismatch",exporters[fmt],damaged,"en")
    altered=deepcopy(prepared)
    altered["findings"][0]["value"]+=10
    computed=independent_id(altered)
    altered["report_provenance"]["report_id"]=computed
    check("Recomputed embedded ID verifies only self-consistency without a trust anchor",computed,
          verify_report_integrity(altered))
    deny("Recomputed archive rejected against independent known ID","report_integrity_expected_mismatch",
         load_report_archive,as_json(altered),expected_report_id=trust)
    deny("Prepared validation parameter rejects recomputed attacker ID","report_integrity_expected_mismatch",
         verify_report_integrity,altered,expected_report_id=trust)
    for fmt in FORMATS:
        for lang in LANGUAGES:
            deny(f"Recomputed ID rejected by {fmt}/{lang}","report_integrity_expected_mismatch",
                 render_report,altered,fmt,lang,expected_report_id=trust)
    from hypnotrust.studio.review_backend import ReviewBackend
    backend=ReviewBackend(object())
    with patch.object(backend,"prepare_report",return_value=altered):
        deny("ReviewBackend forwards independent trusted identifier","report_integrity_expected_mismatch",
             backend.report,{},"json","en",expected_report_id=trust)
    modified=deepcopy(prepared)
    modified["recording"]["duration"]+=5
    deny("Freezing a modified prepared document cannot silently stamp a fresh ID",
         "report_integrity_mismatch",with_report_provenance,modified,captured_at="2026-01-01T00:00:00Z")

    for name,raw in (
        ("truncated",b'{"schema":'),
        ("non-UTF8",b'\xff\xfe{"'),
        ("array root",b'[]'),
        ("null root",b'null'),
        ("nested JSON duplicate",b'{"findings":[],"review":{"status":"x","status":"y"}}'),
        ("root duplicate",b'{"findings":[],"findings":[]}'),
        ("escaped duplicate",b'{"findings":[],"find\\u0069ngs":[]}'),
        ("nonfinite NaN",b'{"findings":[],"value":NaN}'),
        ("nonfinite infinity",b'{"findings":[],"value":Infinity}'),
        ("mixed finding shape",b'{"findings":[2]}'),
        ("untyped provenance",b'{"findings":[],"report_provenance":[]}'),
    ):
        deny(name,"report_archive_invalid",load_report_archive,raw)
    deep='{"audit_nested":'+'['*1000+'0'+']'*1000+','+as_json(prepared)[1:]
    nested=observe(load_report_archive,deep,expected_report_id=trust)
    # CPython builds may hit the depth bound in the parser or encoder first.
    accepted_errors=["ReportIntegrityError:report_archive_invalid",
                     "ReportIntegrityError:report_integrity_mismatch"]
    check("Deeply nested alteration produces controlled refusal",True,nested in accepted_errors)
    CHECKS[-1]["controlled_error"]=nested
    for name,edit,reason in (
        ("missing embedded ID",lambda d:d["report_provenance"].pop("report_id"),"report_archive_unverifiable"),
        ("missing provenance",lambda d:d.pop("report_provenance"),"report_archive_unverifiable"),
        ("unsupported document schema",lambda d:d.update(schema="hypnotrust-studio-report/999"),"report_archive_unverifiable"),
        ("unsupported manifest schema",lambda d:d["report_provenance"].update(schema="ht-report-provenance/999"),"report_archive_unverifiable"),
        ("malformed embedded ID",lambda d:d["report_provenance"].update(report_id="x"*64),"report_integrity_invalid_id"),
    ):
        value=deepcopy(prepared)
        edit(value)
        deny(name,reason,load_report_archive,as_json(value))
    duplicate=archive.decode("utf-8").replace('"report_id":',f'"report_id":"{trust}","report_id":',1)
    deny("Duplicate ID key in complete, otherwise valid archive",
         "report_archive_invalid",load_report_archive,duplicate,expected_report_id=trust)
    overflow=deepcopy(prepared)
    overflow["overflow_fixture"]="MARKER"
    deny("Syntactically valid numeric overflow fails closed","report_archive_invalid",
         load_report_archive,as_json(overflow).replace('"MARKER"',"1e9999"))
    for v in ("f"*63,"ꜰ"*64,17):
        deny(f"Malformed trusted identifier ({type(v).__name__})","report_integrity_invalid_expected_id",
             load_report_archive,archive,expected_report_id=v)
    # A self-consistent document can still fail the declared report structure.
    # This is distinct from authenticating a known-good document with a trusted ID.
    structure=deepcopy(prepared)
    structure.pop("review")
    structure["report_provenance"]["report_id"]=independent_id(structure)
    deny("Missing essential report section despite a matching embedded hash",
         "report_archive_invalid",load_report_archive,as_json(structure),finding="R04-F01")
    deny("Malformed rehashed structure fails trusted-ID check","report_integrity_expected_mismatch",
         load_report_archive,as_json(structure),expected_report_id=trust)
    deny("No uncaught renderer exception for self-consistent malformed report",
         "report_archive_invalid",render_report,structure,"json","en",finding="R04-F01")

def check_target(tmp):
    import_root(ROOT)
    from hypnotrust.studio.report import render_report
    from hypnotrust.studio.report_integrity import canonical_report_id,load_report_archive
    probe=json.loads((tmp/"baseline-probe.json").read_bytes())
    check("R03-F01 baseline reproduced independently with new fixture",
          dict(stale_identifier_retained=True,canonical_identifier_changed=True),probe)
    exported_hashes={}
    for mode in ("immutable_snapshot","current_review"):
        for source_lang in LANGUAGES:
            source=tmp/f"{mode}-{source_lang}.json"
            blob=source.read_bytes()
            prepared=from_export(json.loads(blob))
            expected=independent_id(prepared)
            check(f"Baseline {mode}/{source_lang}: independent canonical SHA-256",
                  prepared["report_provenance"]["report_id"],expected)
            check(f"Target canonical SHA-256 {mode}/{source_lang}",expected,canonical_report_id(prepared))
            restored=load_report_archive(blob,expected_report_id=expected)
            check(f"Baseline archive {mode}/{source_lang} restores exact document",True,restored==prepared)
            check(f"Mode preserved {mode}/{source_lang}",mode,restored["report_provenance"]["mode"])
            for out_lang in LANGUAGES:
                for fmt in FORMATS:
                    data=(tmp/f"{mode}-{out_lang}.{fmt}").read_bytes()
                    new=render_report(restored,fmt,out_lang,reproducible_pdf=True,expected_report_id=expected)
                    check(f"Compatibility {mode}/{source_lang} to {fmt}/{out_lang}",True,data==new)
                    exported_hashes[f"{mode}-{out_lang}.{fmt}"]=sha256(new).hexdigest()
    for lang in LANGUAGES:
        fp=tmp/f"immutable_snapshot-{lang}.json"
        trusted=json.loads(fp.read_bytes())["report_provenance"]["report_id"]
        key=f"immutable_snapshot-{lang}.pdf"
        for seed,epoch in (("41","1"),("113","1777777777")):
            out=tmp/f"new-{lang}-{seed}.pdf"
            subprocess.run([sys.executable,"-B",__file__,"--child","pdf",str(fp),str(out),lang,trusted],
                           env=environment(tmp,seed,epoch),check=True,capture_output=True)
            data=out.read_bytes()
            check(f"Reproducible PDF/{lang}, process seed {seed}",exported_hashes[key],sha256(data).hexdigest())
            check(f"Reproducible PDF/{lang}, process seed {seed} no volatile dates",True,
                  b"/CreationDate" not in data and b"/ModDate" not in data)
    source=(tmp/"immutable_snapshot-bg.json").read_bytes()
    base=from_export(json.loads(source))
    parse_tests(base,source,independent_id(base))
    return exported_hashes

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child",nargs="+")
    args=parser.parse_args()
    if args.child:
        command,*arg=args.child
        if command=="capture":
            capture_baseline(Path(arg[0]),Path(arg[1]))
        else:
            import_root(ROOT)
            from hypnotrust.studio.report import render_report
            from hypnotrust.studio.report_integrity import load_report_archive
            source,dest,lang,trust=arg
            restored=load_report_archive(Path(source).read_bytes(),expected_report_id=trust)
            Path(dest).write_bytes(render_report(restored,"pdf",lang,reproducible_pdf=True,expected_report_id=trust))
        return 0
    head=git(ROOT,"rev-parse","HEAD")
    if head!=PIN:
        assert git(ROOT,"rev-parse","HEAD^1")==PIN
        assert all(p.startswith("audit/ht-p3-aud-r04/") for p in git(ROOT,"diff","--name-only",PIN,head).splitlines())
    with TemporaryDirectory(prefix="ht-r04-archive-") as raw:
        tmp=Path(raw)
        os.environ.update(environment(tmp))
        subprocess.run([sys.executable,"-B",__file__,"--child","capture",str(tmp),str(ROOT.parent/"ht-p3-aud-r03")],
                       env=environment(tmp),check=True,capture_output=True)
        hashes=check_target(tmp)
    counts={s:sum(r["status"]==s for r in CHECKS) for s in ("PASS","FINDING","UNEXPECTED")}
    print(json.dumps(dict(target=PIN,baseline=BASE,count=counts,checks=CHECKS,export_hashes=hashes,
                          runtime={n:version(n) for n in ("matplotlib","numpy","edfio","fonttools","pillow")}),
                     ensure_ascii=False,indent=2,allow_nan=False))
    return 2 if counts["UNEXPECTED"] else int(counts["FINDING"]>0)
if __name__=="__main__":
    raise SystemExit(main())
