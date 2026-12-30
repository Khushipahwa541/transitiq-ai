"""Create standalone demonstration using real precomputed ML inference."""
from pathlib import Path
import json
from .network import STATIONS, LINKS, SCENARIOS
from .planner import Planner
from .rag import Retriever,query_for,fallback

def build():
    root=Path(__file__).resolve().parents[1]
    planner=Planner(root/"artifacts/model.joblib"); retriever=Retriever()
    presets={}
    for name,ctx in SCENARIOS.items():
        edges=planner.infer_edges(ctx)
        # Inference is precomputed; bounded path enumeration and risk sorting run in the browser.
        by_transfer={}
        for label,transfers in [("direct",0),("transfer",1)]:
            evidence=retriever.retrieve(query_for(ctx,{"transfers":transfers}))
            by_transfer[label]={"evidence":evidence,"explanation":fallback({},evidence)}
        presets[name]={"edges":[{"from":a,"to":b,"scheduled":v["scheduled_min"],
                   "delay":v["median_delay"],"upper_delay":v["upper_delay"],"priority":v["priority"]}
                  for (a,b),v in edges.items()],"briefs":by_transfer}
    config=dict(stations=STATIONS,links=LINKS,scenarios=SCENARIOS,
                metrics=json.loads((root/"artifacts/metrics.json").read_text()),presets=presets)
    page=(root/"web/index.html").read_text()
    page=page.replace("/* DEMO_DATA */ null",json.dumps(config,separators=(",",":")).replace("</","<\\/"))
    dest=root.parent/"TransitIQ-AI-Demo.html";dest.write_text(page)
    print(dest, dest.stat().st_size)
if __name__=="__main__":build()
