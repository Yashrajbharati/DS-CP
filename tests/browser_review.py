"""Local Edge rehearsal using a disposable database. Run from the project root."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from datetime import date

import requests
from websockets.sync.client import connect

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.demo_filing import create_sample_filing


def wait(check, seconds=40):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        try:
            result = check()
            if result:
                return result
        except requests.RequestException:
            pass
        time.sleep(.15)
    raise TimeoutError(check)


def rehearse():
    http = requests.Session()
    http.trust_env = False
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory, ExitStack() as stack:
        temp = Path(directory)
        db = temp / "demo.sqlite"
        wrapper = temp / "app.py"
        wrapper.write_text(f"""import runpy,sys
sys.path.insert(0,{str(ROOT)!r})
from src import resource_store,case_store
import src.capacity_preview as cp
for mod in (resource_store,case_store):
    if not hasattr(mod,'original_connect'):
        mod.original_connect=mod._connect
        mod._connect=lambda *a, orig=mod.original_connect, **kw:orig({str(db)!r} if not a or str(a[0])==str(mod.DEFAULT_DB) else a[0])
if not hasattr(cp,'original_preview'):
    cp.original_preview=cp.compare_capacity
    cp.compare_capacity=lambda court,counts,**kw:cp.original_preview(court,counts,db_path={str(db)!r},**kw)
runpy.run_path({str(ROOT/'src/dashboard/app.py')!r})
""")
        from src.resource_store import set_resource_counts
        set_resource_counts(1,25,2,{"staff":1,"courtroom":1,"session":1},db_path=db)
        def start(args):
            p = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            stack.callback(p.terminate)
        with socket.socket() as s:
            s.bind(('127.0.0.1',0))
            port = s.getsockname()[1]
        url = f"http://127.0.0.1:{port}"
        start([sys.executable,'-m','streamlit','run',str(wrapper),'--server.port',str(port),
               '--server.address','127.0.0.1','--server.headless','true'])
        wait(lambda:http.get(url+'/_stcore/health',timeout=1).ok)
        profile=temp/'edge'
        edge=Path(os.environ['ProgramFiles(x86)'])/'Microsoft/Edge/Application/msedge.exe'
        start([str(edge),'--headless=new','--disable-gpu','--no-proxy-server','--disable-background-networking','--no-first-run','--disable-extensions',
               '--remote-debugging-port=0',f'--user-data-dir={profile}',url])
        debug=profile/'DevToolsActivePort'
        wait(lambda:debug.exists() and debug.read_text().strip())
        target=wait(lambda:next((t for t in http.get('http://127.0.0.1:'+debug.read_text().splitlines()[0]+'/json').json()
                                 if t['type']=='page'),None))
        ws=stack.enter_context(connect(target['webSocketDebuggerUrl'],proxy=None,max_size=16_000_000))
        seq=0
        def call(method,**params):
            nonlocal seq
            seq+=1
            ws.send(json.dumps(dict(id=seq,method=method,params=params)))
            while True:
                r=json.loads(ws.recv(timeout=15))
                if r.get('id')==seq:
                    if 'error' in r: raise RuntimeError(r['error'])
                    return r['result']
        def js(expr):
            return call('Runtime.evaluate',expression=expr,returnByValue=True)['result'].get('value')
        docs="const ds=[document,...[...document.querySelectorAll('iframe')].map(f=>f.contentDocument).filter(Boolean)];"
        def see(value):
            print("Checking",value,flush=True)
            wait(lambda:js('(()=>{'+docs+'return ds.some(d=>d.body?.innerText.includes('+json.dumps(value)+'))})()'))
        def click(label,selector='button'):
            wait(lambda:js('(()=>{'+docs+'const e=ds.flatMap(d=>[...d.querySelectorAll('+json.dumps(selector)+')]).find(e=>e.innerText.trim().includes('+json.dumps(label)+') && e.getBoundingClientRect().width && !e.disabled);if(e){e.click();return true}})()'))
        try:
            see('Administrator sign-in')
            js("""(() => {
                const set = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;
                for (const [name, value] of [['username', 'administrator1'], ['current-password', '1234']]) {
                    const input = document.querySelector('input[autocomplete="' + name + '"]');
                    set.call(input, value);
                    input.dispatchEvent(new Event('input', {bubbles:true}));
                }
            })()""")
            click('Sign in')
            see('Ongoing cases')
            click('Register filing')
            for i in (1,2,3):
                see('Upload a case filing')
                pdf=temp/f'case{i}.pdf'
                pdf.write_bytes(create_sample_filing(f'REVIEW/{i}',date.today()))
                doc=call('DOM.getDocument')['root']['nodeId']
                node=call('DOM.querySelector',nodeId=doc,selector='input[type=file]')['nodeId']
                call('DOM.setFileInputFiles',nodeId=node,files=[str(pdf)])
                see('Review the delay prediction')
                see('Confirm & Register Case')
                click('Confirm & Register Case')
                see('Estimated time to close')
                see('1,311')
                if i<3: click('Upload another PDF')
            click('Resources','[data-testid="stSidebar"] label')
            see('Available quantities')
            see('Resources by ongoing case')
            step='document.querySelector(\'[data-testid="stNumberInputStepUp"]\')'
            wait(lambda:js('Boolean('+step+')'));js(step+'.click()')
            see('Resource quantities saved and allocations updated.')
            click('Overview','[data-testid="stSidebar"] label')
            see('Ongoing cases');click('Open case record')
            see('Estimated time to close');click('Close case','summary')
            click('Close case');see('Solved Cases')
            see('Open solved case')
            print('Browser verified: intake, all three forecasts, historical evidence, ongoing cases, live allocation and disposal.')
        finally:
            pass


if __name__=='__main__':
    rehearse()
