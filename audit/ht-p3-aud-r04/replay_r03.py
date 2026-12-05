"""Replay published R03 routines against pinned revisions without editing their files."""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile

ROOT=Path(__file__).resolve().parents[2]
BASE="1a488903c5221df657d09857e137d98fb7ce2c4a"
TARGET="45de6e9ff1324ffafd0eca5f584ce55584983f06"
AUDIT="3ab8ac236ba93c572689865b31ae80b245b6b563"
CHECKOUT=ROOT.parent/"ht-p3-aud-r03"

mode=sys.argv.pop(1)
filename={"baseline":"verify_reports.py","reports":"verify_reports.py","selection":"verify_selection.py",
          "regressions":"replay.py"}[mode]
relative=f"audit/ht-p3-aud-r03/{filename}"
raw=subprocess.check_output(["git","-C",CHECKOUT,"show",f"{AUDIT}:{relative}"])
assert raw==(CHECKOUT/relative).read_bytes()
print(f"Published {filename} SHA-256 {sha256(raw).hexdigest()}",file=sys.stderr)
target=CHECKOUT if mode=="baseline" else ROOT
adapted=raw if mode=="baseline" else raw.replace(BASE.encode(),TARGET.encode(),1)
if mode=="reports":
    old=b'''    issued=json.loads(render_report(damaged,"json","en"))
    check("Modified archived content cannot render under previous content identifier",
          True,issued["report_provenance"]["report_id"]!=manifest["report_id"],finding="R03-F01")'''
    new=b'''    reject("Modified archived content cannot render under previous content identifier",
           "report_integrity_mismatch",render_report,damaged,"json","en")'''
    assert adapted.count(old)==1
    adapted=adapted.replace(old,new)
def run(entry):
    sys.argv[0]=str(entry)
    exec(compile(adapted,str(entry),"exec"),{"__name__":"__main__","__file__":str(entry)})

if mode=="reports":
    # The PDF subprocess needs the same adapted script at a physical path.
    with NamedTemporaryFile(dir=Path(__file__).parent,suffix=".py",delete=False) as handle:
        handle.write(adapted)
        entry=Path(handle.name)
    try:
        run(entry)
    finally:
        entry.unlink()
else:
    run(target/relative)
