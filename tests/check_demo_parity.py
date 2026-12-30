"""Optional Node.js check: compares browser path scoring to Python backend."""
import json, shutil, subprocess, tempfile
from pathlib import Path
from transitiq.network import STATIONS,SCENARIOS
from transitiq.planner import Planner
ROOT=Path(__file__).resolve().parents[1]
def main():
    demo=ROOT.parent/"TransitIQ-AI-Demo.html"
    if not demo.exists():raise SystemExit("Run python -m transitiq.demo first.")
    script=demo.read_text().split("<script>",1)[1].split("</script>",1)[0].rsplit("start();",1)[0]
    p=Planner(ROOT/"artifacts/model.joblib")
    cases=[]
    for name,ctx in SCENARIOS.items():
        for a in STATIONS:
            for b in STATIONS:
                if a==b:continue
                for risk in (0,.6,1):
                    routes=p.routes(a,b,ctx,risk)
                    cases.append([name,a,b,risk,routes[0]["score"],len(routes)])
    assert shutil.which("node"),"Node.js is required for this optional check"
    suffix="""
const cases=JSON.parse(process.argv[2]);
for(const [scenario,a,b,risk,score,count] of cases){
 const routes=offlineRoutes(scenario,a,b,risk);
 if(routes.length!==count||Math.abs(routes[0].score-score)>.011)throw Error(JSON.stringify({scenario,a,b,risk,score,actual:routes[0].score}));
}
console.log('Offline graph parity passed: '+cases.length+' scenarios / station pairs / risk levels.');
"""
    with tempfile.TemporaryDirectory() as path:
        js=Path(path)/"check.js";js.write_text(script+suffix)
        subprocess.run(["node",str(js),json.dumps(cases)],check=True)
if __name__=="__main__":main()
