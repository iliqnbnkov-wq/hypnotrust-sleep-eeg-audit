"""Verify retained evidence and assemble the final R04 machine-readable index."""
import json
from hashlib import sha256
from pathlib import Path

HERE=Path(__file__).resolve().parent
TARGET="45de6e9ff1324ffafd0eca5f584ce55584983f06"
BASE="1a488903c5221df657d09857e137d98fb7ce2c4a"
AUDIT="3ab8ac236ba93c572689865b31ae80b245b6b563"
PLAN="fd91fdca08f2c69c82f40da57eed84f9e9d8289fe32f60fc1ed2411471eb4963"

def read(name,root=HERE):
    return json.loads((root/name).read_text(encoding="utf-8-sig"))

def save(name,data):
    (HERE/name).write_bytes((json.dumps(data,ensure_ascii=False,indent=2)+"\n").encode())

def main():
    archive=read("archive-checks.json")
    assert [archive["baseline"],archive["target"]]==[BASE,TARGET]
    assert archive["count"]==dict(PASS=151,FINDING=2,UNEXPECTED=0),archive["count"]
    assert sum(c["check"].startswith("Compatibility ") and c["status"]=="PASS" for c in archive["checks"])==32
    assert len(archive["export_hashes"])==16
    assert {c["finding"] for c in archive["checks"] if c["status"]=="FINDING"}=={"R04-F01"}
    suites={}
    for file,target,passed,findings in (
        ("replay-baseline.json",BASE,48,1),("replay-reports.json",TARGET,49,0),
        ("review-engine.json",TARGET,27,0),
    ):
        result=read(file)
        assert result["revision"]==target
        assert all(result["count"][key]==expect for key,expect in
                   (("PASS",passed),("FINDING",findings),("UNEXPECTED",0)))
        suites[file]={"passed":passed,"findings":findings,"exit":int(findings>0)}
    selection=read("replay-selection.json")
    assert selection["revision"]==TARGET and selection["passed"]==28
    assert all(c["expected"]==c["actual"] for c in selection["checks"])
    suites["replay-selection.json"]={"passed":28,"findings":0,"exit":0}
    for mode,c in (("isolation",93),("regressions",118),("historical",7)):
        name=f"r02-{mode}.json"
        data=read(name)
        assert data["revision"]==TARGET and data["passed"]==c and data["failed"]==0
        suites[name]={"passed":c,"findings":0,"exit":0}
    assert read("r02-historical.json")["plans"]["canonical"]["index_plan_sha256"]==PLAN
    suites["r02-historical.json"]["baseline_plan_identical"]=True
    suites["archive-checks.json"]={"passed":151,"findings":2,"exit":1}
    ci=read("ci.json")
    assert ci["pr"]==dict(number=8,draft=True,merged=False,head=TARGET,base=BASE)
    assert len(ci["runs"])==2 and all(r["conclusion"]=="success" and len(r["jobs"])==2
                       and all(j["conclusion"]=="success" for j in r["jobs"]) for r in ci["runs"])
    index={name:sha256((HERE/name).read_bytes()).hexdigest() for name in (*suites,"ci.json")}
    save("TEST_EVIDENCE.json",dict(schema="ht-p3-aud-r04-test-evidence/1",target=TARGET,baseline=BASE,
         published_r03_audit=AUDIT,suites=suites,sha256=index,archive_runtime=archive["runtime"],
         cross_version_byte_comparisons=32,ci=ci))
    r03=read("FINDINGS.json",HERE.parents[2]/"ht-p3-aud-r03"/"audit"/"ht-p3-aud-r03")
    resolved=[f|{"evidence":{"report-checks.json":"replay-reports.json",
                "selection-checks.json":"replay-selection.json"}.get(f["evidence"],f["evidence"])}
                for f in r03["resolved"]]
    resolved.append(dict(id="R03-F01",severity="P2",status="RESOLVED",
        evidence=["replay-baseline.json","replay-reports.json","archive-checks.json"]))
    assert len(resolved)==13
    save("FINDINGS.json",dict(schema="ht-p3-aud-r04-findings/1",target=TARGET,baseline=BASE,
         verdict="PASS",recommendation="controlled release integration",resolved=resolved,
         open=[dict(id="R04-F01",severity="P3",status="UNRESOLVED",release_blocking=False,
              expected_bg="Контролиран отказ при липса на задължителна структура",
              observed_bg="Самосъгласуван JSON без review минава помощното зареждане без доверен ID, а JSON износът прекъсва с KeyError.",
              scope_bg="Довереният режим отхвърля същия изменен архив преди износ.",
              evidence="archive-checks.json")]))
if __name__=="__main__":
    main()
