"""Build the acceptance evidence index and validate required passing outputs."""
import hashlib
import json
from pathlib import Path
from PIL import Image

AUDIT=Path(__file__).resolve().parent
PIN="1a488903c5221df657d09857e137d98fb7ce2c4a"
BASE="57815e9bccb35285ddc56d014b8327c0c5aa10ed"

def read(name,root=AUDIT):
    return json.loads((root/name).read_text(encoding="utf-8-sig"))

def main():
    suites={}
    for mode,c in (("isolation",93),("regressions",118),("historical",7)):
        key=f"r02-{mode}.json"
        data=read(key)
        assert data["revision"]==PIN and data["passed"]==c and data["failed"]==0
        suites[key]={"passed":c,"failed":0,"exit":0}
    history=read("historical-prior.json",AUDIT.parents[2]/"ht-p3-aud-r02"/"audit"/"ht-p3-aud-r02")
    assert history["plans"]["canonical"]==read("r02-historical.json")["plans"]["canonical"]
    suites["r02-historical.json"]["baseline_plan_identical"]=True
    engine=read("review-engine.json")
    assert engine["count"]==dict(PASS=27,FINDING=0,UNEXPECTED=0,SKIPPED=0)
    selection=read("selection-checks.json")
    assert selection["passed"]==28 and all(x["expected"]==x["actual"] for x in selection["checks"])
    reports=read("report-checks.json")
    assert reports["count"]==dict(PASS=48,FINDING=1,UNEXPECTED=0)
    suites.update({"review-engine.json":{"passed":27,"failed":0,"exit":0},
                   "selection-checks.json":{"passed":28,"failed":0,"exit":0},
                   "report-checks.json":{"passed":48,"findings":1,"unexpected":0,"exit":1}})
    ci=read("ci.json")
    assert ci["pr"]["head"]==PIN and ci["pr"]["base"]==BASE and ci["pr"]["draft"] and not ci["pr"]["merged"]
    assert all(len(run["jobs"])==2 and all(j["conclusion"]=="success" for j in run["jobs"]) for run in ci["runs"])
    deps=read("dependency-checks.json")
    assert len(deps["direct_dependencies"])==11 and deps["pip_check_returncode"]==0
    assert all(d["installed"]==d["pinned"] and d["missing_or_changed"]==0 for d in deps["direct_dependencies"])
    b=read("browser.json")
    assert b["revision"]==PIN
    assert {(c["language"],tuple(c["viewport"])) for c in b["cases"]}=={
        (lang,size) for lang in ("en","bg") for size in ((1920,1080),(1366,768))}
    screenshots={}
    for case in b["cases"]:
        assert len(case["checks"])>=15
        assert len(case["screenshots"])==3
        for filename in case["screenshots"]:
            path=AUDIT/"screenshots"/filename
            with Image.open(path) as image:
                assert image.format=="PNG" and list(image.size)==case["viewport"]
                image.verify()
            screenshots[f"screenshots/{filename}"]={"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                                                     "viewport":case["viewport"],"language":case["language"]}
    assert len(screenshots)==12 and len(list((AUDIT/"screenshots").glob("*.png")))==12
    bench={}
    keys=["measured_seconds","windows_per_channel","channel_windows","quality_entries","deviation_entries"]
    for h,key in ((1,"1h"),(8,"8h"),(24,"24h"),(1,"1h-repeat")):
        file=f"benchmark-{key}.json"
        d=read(file)
        assert d["scope"]=="synthetic" and d["synthetic_analysis"]["channel_windows"]==h*1440
        assert d["synthetic_analysis"]["measured_seconds"]==h*3600
        assert len(d["recordings"])==1 and set(d["recordings"][0]["reports"])=={"html","json","csv","pdf"}
        bench[file]=dict(d["synthetic_analysis"],peak_mib=d["peak_process_rss_mib"],
                         window_median_seconds=d["recordings"][0]["native_window_median_s"],
                         queue_median_seconds=d["recordings"][0]["queue_median_s"],exit=0)
    assert all(bench["benchmark-1h.json"][k]==bench["benchmark-1h-repeat.json"][k] for k in keys)
    assert read("benchmark-1h.json")["recordings"][0]["budget"]==read(
        "benchmark-1h-repeat.json")["recordings"][0]["budget"]
    payload=dict(schema="ht-p3-aud-r03-test-evidence/1",target=PIN,baseline=BASE,
                 suites=suites,browser={"file":"browser.json","chrome_version":b["browser_version"],
                     "case_count":len(b["cases"]),"checks":sum(len(c["checks"]) for c in b["cases"]),
                     "screenshots":screenshots},ci=ci,
                 dependency_check={"file":"dependency-checks.json","verified_hashes":sum(
                     r["checked_sha256"] for r in deps["direct_dependencies"]),
                     "python_files_syntax_checked":deps["python_files_syntax_checked"]},
                 benchmarks=bench,original_aud04_06="15ba58889ad2d005d80139e3a6259d994fafd841")
    (AUDIT/"TEST_EVIDENCE.json").write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

if __name__=="__main__":
    main()
