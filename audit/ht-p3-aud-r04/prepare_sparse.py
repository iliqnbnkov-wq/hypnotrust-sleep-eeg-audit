"""Build the sparse audit object pack from an existing copy, without data blobs."""
import ast
import importlib.util
import subprocess
from pathlib import Path

BASE = "45de6e9ff1324ffafd0eca5f584ce55584983f06"
AUDIT = Path(__file__).resolve().parent
DEST = AUDIT.parent.parent
SOURCE = DEST.parent / "hypnotrust-008b"

def git(repo, *args, **kwargs):
    return subprocess.check_output(["git", "-C", repo, *args], **kwargs)

def entries():
    result = {}
    for entry in git(SOURCE, "ls-tree", "-rzt", BASE).split(b"\0"):
        if entry:
            header, path = entry.decode().split("\t", 1)
            mode, kind, oid = header.split()
            result[path] = (mode, kind, oid)
    return result

def allowlist(tree):
    modules = {}
    for path in tree:
        if path.endswith(".py") and path.startswith(("src/hypnotrust/", "core/")):
            name = path.removeprefix("src/").removesuffix(".py").replace("/", ".")
            modules[name.removesuffix(".__init__")] = path
    pending = [
        "core.metrics", "core.prediction", "core.review_queue", "core.uncertainty_adapter",
        "hypnotrust.calibration", "hypnotrust.studio.reliability",
        "hypnotrust.studio.review_experiment", "hypnotrust.studio.ux.pages_analysis",
    ]
    chosen = set()
    while pending:
        name = pending.pop()
        if name not in modules or modules[name] in chosen:
            continue
        path = modules[name]
        assert "/test_" not in path, path
        chosen.add(path)
        package = name if path.endswith("/__init__.py") else name.rpartition(".")[0]
        parts = name.split(".")
        pending.extend(".".join(parts[:i]) for i in range(1, len(parts)))
        for node in ast.walk(ast.parse(git(SOURCE, "show", f"{BASE}:{path}"))):
            if isinstance(node, ast.Import):
                pending.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    base = importlib.util.resolve_name("." * node.level + base, package)
                pending.append(base)
                pending.extend(f"{base}.{alias.name}" for alias in node.names)
    catalog = "src/hypnotrust/studio/sleep_edf_development.json"
    check = subprocess.run(
        ["git", "-C", SOURCE, "grep", "-q", "-i", "-E",
         "SC(409|41[0-9])|subject[ _-]*0?9", BASE, "--", catalog],
        check=False,
    )
    assert check.returncode == 1, "Development metadata must pass the protected-label gate"
    return sorted(chosen | {"requirements-studio.txt", catalog, "scripts/studio_release_bench.py", "app/studio_ux.py", "app/.streamlit/config.toml", ".github/workflows/studio-ci.yml", "docs/phase3/unified_workstation/RELEASE_VERIFICATION.md", "docs/phase3/unified_workstation/FINAL_AUDIT_REMEDIATION.bg.md", "docs/phase3/unified_workstation/ARCHIVED_REPORT_INTEGRITY.bg.md"})

def main():
    tree = entries()
    paths = allowlist(tree)
    assert all(tree[path][0] == "100644" for path in paths)
    (AUDIT / "allowlist.txt").write_text("\n".join(paths) + "\n", encoding="ascii")
    root = git(SOURCE, "rev-parse", f"{BASE}^{{tree}}").strip().decode()
    objects = {BASE, root}
    objects.update(oid for path, (_, kind, oid) in tree.items() if kind == "tree" or path in paths)
    data = ("\n".join(sorted(objects)) + "\n").encode()
    pack = git(SOURCE, "pack-objects", "--stdout", "--window=0", "--no-reuse-delta", "--no-reuse-object", input=data)
    result = git(DEST, "index-pack", "--stdin", "--promisor", input=pack)
    actual = set(git(DEST, "cat-file", "--batch-all-objects", "--batch-check=%(objectname)").decode().splitlines())
    assert actual == objects, actual ^ objects
    (DEST / ".git" / "shallow").write_bytes((BASE + "\n").encode())
    pattern = ("\n".join("/" + path for path in paths) + "\n").encode()
    git(DEST, "sparse-checkout", "set", "--no-cone", "--stdin", input=pattern)
    print(f"Allowlist before checkout: {len(paths)} paths. Verified {len(actual)} objects. {result.decode().strip()}")

if __name__ == "__main__":
    main()
