"""Real headless Chrome acceptance using only loopback and generated EDF input."""
from __future__ import annotations

import argparse
from datetime import time as clock_time
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import edfio
import numpy as np
from playwright.sync_api import sync_playwright, expect

ROOT=Path(__file__).resolve().parents[2]
AUDIT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT),str(ROOT/"src")]
from hypnotrust.studio.registry import Registry
from hypnotrust.studio.ux.i18n import ux_translate

PIN="1a488903c5221df657d09857e137d98fb7ce2c4a"

def make_signal(path, variant=0):
    fs=100
    n=75*fs
    t=np.arange(n)/fs
    x=(32+variant)*np.sin(2*np.pi*10*t)
    x[(t>=5)&(t<10)]=0
    x[(t>=25)&(t<30)]=0
    y=24*np.cos(2*np.pi*3*t)
    y[(t>=15)&(t<20)]=0
    sig=[edfio.EdfSignal(data,fs,label=name,physical_dimension="uV",physical_range=(-300,300))
         for data,name in [(x,"EEG Fpz-Cz"),(y,"EEG Pz-Oz")]]
    ann=[edfio.EdfAnnotation(0,30,"Sleep stage W"),edfio.EdfAnnotation(30,30,"Sleep stage 2")]
    edfio.Edf(sig,starttime=clock_time(0),annotations=ann).write(path)

def wait_for(predicate, seconds=25):
    deadline=time.monotonic()+seconds
    while time.monotonic()<deadline:
        value=predicate()
        if value:
            return value
        time.sleep(.15)
    raise RuntimeError("Timed out waiting for expected synthetic registry state")

def boot(tmp, port):
    log=(tmp/"server.log").open("w+b")
    env=os.environ.copy()
    env.update(HYPNOTRUST_STUDIO_DATA=str(tmp/"registry"),_MNE_FAKE_HOME_DIR=str(tmp),
               MNE_DONTWRITE_HOME="true",MPLBACKEND="Agg",MPLCONFIGDIR=str(tmp/"mpl"),
               PYTHONDONTWRITEBYTECODE="1")
    process=subprocess.Popen([sys.executable,"-B","-m","streamlit","run","studio_ux.py",
         "--server.address=127.0.0.1",f"--server.port={port}","--server.headless=true",
         "--browser.gatherUsageStats=false"],cwd=ROOT/"app",env=env,stdout=log,stderr=log,
         creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    def ready():
        if process.poll() is not None:
            raise RuntimeError("Streamlit exited before readiness")
        try:
            with urlopen(f"http://127.0.0.1:{port}/_stcore/health",timeout=1) as r:
                return r.status==200
        except OSError:
            return False
    try:
        wait_for(ready,25)
    except BaseException:
        process.kill()
        process.wait()
        log.close()
        raise
    return process,log

def exercise(browser,lang,width,height,*,screenshots=True):
    label=lambda key:ux_translate(lang,key)
    checks=[]
    images=[]
    blocked_requests=set()
    with TemporaryDirectory(prefix="ht-r03-browser-") as raw:
        tmp=Path(raw)
        reg=Registry(tmp/"registry")
        reg.register("SIM-ACCEPT","synthetic")
        reg.set_setting("language",lang)
        sample=tmp/"generated-acceptance.edf"
        make_signal(sample)
        # Second synthetic record is available for testing cross-record selection.
        second=tmp/"generated-other.edf"
        make_signal(second,8)
        person2=reg.register("SIM-OTHER","synthetic")
        with second.open("rb") as file:
            rid2=reg.import_recording(person2,second.name,file,"synthetic")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1",0))
            port=sock.getsockname()[1]
        host=f"http://127.0.0.1:{port}"
        server,log=boot(tmp,port)
        context=browser.new_context(viewport={"width":width,"height":height},device_scale_factor=1,locale=lang,
                                    accept_downloads=True)
        def local_only(route):
            if route.request.url.startswith(host+"/"):
                route.continue_()
            else:
                blocked_requests.add(route.request.resource_type)
                route.abort()
        context.route("**/*",local_only)
        page=context.new_page()
        page.set_default_timeout(22000)
        def btn(name):
            return page.get_by_role("button",name=label(name),exact=True)
        def key(name):
            return page.locator(".st-key-"+name)
        def action(name):
            return key(name).get_by_role("button")
        def select(loc, option):
            loc.get_by_role("combobox").click()
            page.get_by_role("option",name=option,exact=True).click()
        def verify(name,cond):
            if not cond:
                raise AssertionError(name)
            checks.append(name)
        def snap(stage):
            if not screenshots:
                return
            page.evaluate("document.fonts.ready")
            page.wait_for_timeout(250)
            dest=AUDIT/"screenshots"/f"{lang}-{width}x{height}-{stage}.png"
            dest.parent.mkdir(exist_ok=True)
            page.screenshot(path=dest,animations="disabled",timeout=15000)
            images.append(dest.name)
        def download(widget,output):
            with page.expect_download(timeout=45000) as cfg:
                action(widget).click()
            data=cfg.value
            path=tmp/output
            data.save_as(path)
            return path.read_bytes()
        try:
            page.goto(host,wait_until="domcontentloaded")
            expect(action("nav_registry")).to_be_visible(timeout=35000)
            verify("exact browser viewport",page.evaluate("[innerWidth,innerHeight]")==[width,height])
            action("nav_registry").click()
            imp=page.get_by_text(label("import_edf"),exact=True)
            expect(imp).to_be_visible()
            form=page.get_by_test_id("stForm").filter(has=btn("save_record"))
            if not form.is_visible():
                imp.click()
            expect(form).to_be_visible()
            select(form.get_by_test_id("stSelectbox").nth(0),"SIM-ACCEPT")
            select(form.get_by_test_id("stSelectbox").nth(1),label("dataset_synthetic"))
            form.locator('input[type="file"]').set_input_files(str(sample))
            expect(btn("save_record")).to_be_enabled()
            btn("save_record").click()
            rec=wait_for(lambda:next((r for r in reg.recordings() if r["participant"]=="SIM-ACCEPT"),None))
            rid=rec["id"]
            verify("browser uploaded synthetic EDF into active isolated registry",rec["dataset"]=="synthetic" and rec["duration"]==75)
            expect(key("active_recording")).to_contain_text("SIM-ACCEPT")
            action("nav_lab").click()
            spectral_tab=page.get_by_role("tab",name=label("spectra"),exact=True)
            expect(spectral_tab).to_be_visible(timeout=50000)
            expect(page.get_by_role("button",name="Stop",exact=True)).to_have_count(0,timeout=50000)
            spectral_tab.click()
            expect(spectral_tab).to_have_attribute("aria-selected","true")
            expect(action("ux_save_spectral")).to_be_visible(timeout=50000)
            action("ux_save_spectral").click()
            wait_for(lambda:reg.latest(rid).get("spectral"))
            verify("browser saves native spectral analysis",True)
            snap("lab")
            action("nav_quality").click()
            btn("run_quality").click()
            q=wait_for(lambda:reg.latest(rid).get("quality"))
            verify("browser quality scan flags generated artifacts",q["result"]["flag_count"]>=3)
            action("nav_findings").click()
            prefix="ht007_"+rid
            suffix="_bg" if lang=="bg" else ""
            lane=key(prefix+"_lane"+suffix)
            expect(lane).to_be_visible()
            select(lane,label("review_lane_technical"))
            expect(action("ht007_open_lab")).to_be_visible()
            expect(page.locator('[class*="st-key-ev_panel_jump_"] button')).to_have_count(1)
            select(lane,label("review_lane_respiratory"))
            expect(action("ht007_open_lab")).to_have_count(0)
            expect(page.locator('[class*="st-key-ev_panel_jump_"] button')).to_have_count(0)
            verify("empty lane clears specialist and evidence-panel Lab actions",True)
            select(lane,label("review_lane_technical"))
            expect(action("ht007_open_lab")).to_be_visible()
            action("ht007_open_lab").click()
            expect(action("ht007_return_group")).to_be_visible()
            action("ht007_return_group").click()
            expect(action("ht007_open_report")).to_be_visible()
            verify("validated Findings Lab Findings round trip",True)
            selector=page.get_by_test_id("stSelectbox").filter(has_text=label("review_group_decision"))
            expect(selector).to_be_visible()
            select(selector,label("review_state_interesting"))
            btn("review_save_group").click()
            def reviewed():
                from hypnotrust.studio.review_store import saved_group_reviews
                return saved_group_reviews(reg,rid)
            decisions=wait_for(reviewed)
            verify("browser specialist decision persisted",any(x["status"]=="interesting" for x in decisions.values()))
            snap("findings")
            action("ht007_open_report").click()
            expect(action("ux_rep_dl_json")).to_be_visible()
            frozen=json.loads(download("ux_rep_dl_json","snapshot.json"))
            manifest=frozen["report_provenance"]
            verify("browser export is a frozen report with decision revision",
                   manifest["mode"]=="immutable_snapshot" and bool([x for x in manifest["decision_revisions"].values() if x]))
            pdf=download("ux_rep_dl_pdf","snapshot.pdf")
            verify("browser frozen PDF default is reproducible",pdf.startswith(b"%PDF-") and b"/CreationDate" not in pdf)
            snap("report")
            page.get_by_text(label("report_current_review"),exact=True).first.click()
            expect(action("ht007_capture_review_selected_only")).to_be_visible()
            expect(action("ux_rep_dl_json")).to_be_visible()
            current=json.loads(download("ux_rep_dl_json","current.json"))
            verify("browser current-review export has distinct mode and identifier",
                   current["report_provenance"]["mode"]=="current_review" and
                   current["report_provenance"]["report_id"]!=manifest["report_id"])
            # New evidence arrives while selected current report is open.
            rev=reg.save_analysis(rid,"quality",q["settings"],q["result"])
            verify("external synthetic analysis advances evidence revision",rev!=q["id"])
            action("nav_lab").click()
            expect(action("ht007_return_group")).to_have_count(0)
            expect(page.locator('[class*="st-key-ev_panel_jump_"] button')).to_have_count(0)
            verify("Lab rerender clears a group from an older evidence revision",True)
            select(key("active_recording"),"SIM-OTHER · "+rid2[:8])
            expect(key("active_recording")).to_contain_text("SIM-OTHER")
            expect(action("ht007_return_group")).to_have_count(0)
            verify("recording switch leaves no controls for previous group",True)
            verify("final viewport has no horizontal document overflow",
                   page.evaluate("document.documentElement.scrollWidth <= innerWidth+1"))
            verify("no Workstation rendering exception",page.get_by_test_id("stException").count()==0)
        except Exception:
            print("Completed synthetic checks:", checks, file=sys.stderr)
            print("Rendered buttons:", page.get_by_role("button").all_text_contents()[:55], file=sys.stderr)
            print("App exceptions:", page.get_by_test_id("stException").all_text_contents(), file=sys.stderr)
            raise
        finally:
            context.close()
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
            log.close()
    return dict(language=lang,viewport=[width,height],checks=checks,screenshots=images,
                blocked_external_resource_types=sorted(blocked_requests))

def main():
    expect.set_options(timeout=18000)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chrome",type=Path,required=True)
    parser.add_argument("--one",action="store_true")
    parser.add_argument("--case",choices=("en-1920","bg-1920","en-1366","bg-1366"))
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    cases=[]
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=args.chrome,headless=True,
                args=["--disable-background-networking","--disable-sync","--no-first-run",
                      "--disable-component-update","--disable-features=OptimizationHints,MediaRouter"])
        configs=[("en",1920,1080),("bg",1920,1080),("en",1366,768),("bg",1366,768)]
        if args.case:
            configs=[x for x in configs if f"{x[0]}-{x[1]}"==args.case]
        for lang,w,h in configs[:1] if args.one else configs:
            print(f"Browser acceptance {lang} {w}x{h}",file=sys.stderr,flush=True)
            cases.append(exercise(browser,lang,w,h,screenshots=not args.one))
            if args.output:
                args.output.write_text(json.dumps(dict(revision=PIN,browser_version=browser.version,
                                     engine="headless Chromium",cases=cases),ensure_ascii=False,indent=2)+"\n",
                                     encoding="utf-8")
        evidence=dict(revision=PIN,browser_version=browser.version,engine="headless Chromium",cases=cases)
        browser.close()
    value=json.dumps(evidence,ensure_ascii=False,indent=2)
    if args.output:
        args.output.write_text(value+"\n",encoding="utf-8")
    print(value)
if __name__=="__main__":
    main()
