"""Check the exact Studio direct requirements and their installed RECORD digests."""
from __future__ import annotations

import ast
from base64 import urlsafe_b64encode
from hashlib import sha256
from importlib.metadata import distribution, version
import json
from pathlib import Path
import platform
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
AUDIT=Path(__file__).resolve().parent

def main():
    requirement_path=ROOT/"requirements-studio.txt"
    data=[]
    for line in requirement_path.read_text(encoding="utf-8").splitlines():
        if not (line and not line.startswith("#")):
            continue
        name,pin=line.split("==")
        package=distribution(name)
        counts={"checked_sha256":0,"missing_or_changed":0,"no_sha256":0}
        for entry in package.files or ():
            spec=entry.hash
            if spec is None or spec.mode!="sha256":
                counts["no_sha256"]+=1
                continue
            path=Path(package.locate_file(entry))
            if not path.is_file():
                counts["missing_or_changed"]+=1
                continue
            with path.open("rb") as stream:
                from hashlib import file_digest
                actual=urlsafe_b64encode(file_digest(stream,"sha256").digest()).decode().rstrip("=")
            counts["checked_sha256"]+=1
            if actual!=spec.value:
                counts["missing_or_changed"]+=1
        data.append(dict(package=name,pinned=pin,installed=package.version,**counts))
    verify=subprocess.run([sys.executable,"-B","-m","pip","check"],capture_output=True,check=False,text=True)
    names=(AUDIT/"allowlist.txt").read_text(encoding="ascii").splitlines()
    source=0
    for name in names:
        if name.endswith(".py"):
            ast.parse((ROOT/name).read_bytes(),filename=name)
            source+=1
    import matplotlib.ft2font
    import matplotlib
    font=Path(matplotlib.get_data_path())/"fonts"/"ttf"/"DejaVuSans.ttf"
    value=dict(python=platform.python_version(),platform=platform.system(),direct_dependencies=data,
               pip_check_returncode=verify.returncode,python_files_syntax_checked=source,
               rendering_runtime={"fonttools":version("fonttools"),"pillow":version("pillow"),
                                  "freetype":matplotlib.ft2font.__freetype_version__,
                                  "dejavu_sans_sha256":sha256(font.read_bytes()).hexdigest()})
    print(json.dumps(value,indent=2))
    return int(verify.returncode!=0 or any(r["pinned"]!=r["installed"] or
               not r["checked_sha256"] or r["missing_or_changed"] for r in data))
if __name__=="__main__":
    raise SystemExit(main())
