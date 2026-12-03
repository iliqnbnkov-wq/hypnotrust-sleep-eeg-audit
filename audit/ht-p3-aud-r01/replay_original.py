"""Run an immutable, previously published audit script with the selected checkout."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parents[2]
AUDITS = {
    "01": ("a2f8b9a4b19afc4bc621a6524d1a0e4edb4d72d3", "ht-p3-aud-01"),
    "02": ("c3b99779f5b477ff0ce15e5f92a249b66c5ec4bc", "ht-p3-aud-02"),
}

def original(audit):
    sha, directory = AUDITS[audit]
    script = f"audit/{directory}/run_synthetic.py"
    source = subprocess.check_output(["git", "-C", HERE.parent / directory, "show", f"{sha}:{script}"])
    return source, script

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", choices=AUDITS)
    parser.add_argument("checkout", type=Path)
    args = parser.parse_args()
    source, script = original(args.audit)
    entry = args.checkout.resolve() / script
    print(f"Published script SHA256 {hashlib.sha256(source).hexdigest()}", file=sys.stderr)
    sys.argv[:] = [str(entry), "--stage", "all"]
    exec(compile(source, str(entry), "exec"), {"__name__": "__main__", "__file__": str(entry)})

if __name__ == "__main__":
    main()
