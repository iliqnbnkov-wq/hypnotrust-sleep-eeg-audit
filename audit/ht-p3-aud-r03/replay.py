"""Run original SHA-verified audit code against the R03 checkout without rewriting it."""
from pathlib import Path
from hashlib import sha256
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
PIN="1a488903c5221df657d09857e137d98fb7ce2c4a"
SOURCES={
    "r02":("ht-p3-aud-r02","b564d5b2ee2791519d00bcefd9eca24f07d6e5a8",
           "verify_subject_isolation.py","92c0313183c1974cb5f2f5bf8ff0f48aaeac28a36e64cc5316a23323470e240c"),
    "04-06":("ht-p3-aud-04-06","15ba58889ad2d005d80139e3a6259d994fafd841",
             "run_synthetic.py","77df5693692d11d6c86fbf7a994ad214ff653e6704cf88d5f6bf2fcf2e3e682f"),
}
name=sys.argv.pop(1)
directory,commit,script,digest=SOURCES[name]
relative=f"audit/{directory}/{script}"
raw=subprocess.check_output(["git","-C",ROOT.parent/directory,"show",f"{commit}:{relative}"])
assert sha256(raw).hexdigest()==digest
original=b'PIN="57815e9bccb35285ddc56d014b8327c0c5aa10ed"'
if name=="r02":
    original=b'PIN = "57815e9bccb35285ddc56d014b8327c0c5aa10ed"'
assert raw.count(original)==1
adapted=raw.replace(original,f'PIN="{PIN}"'.encode())
entry=ROOT/relative
sys.argv[0]=str(entry)
exec(compile(adapted,str(entry),"exec"),{"__name__":"__main__","__file__":str(entry)})
