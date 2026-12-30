"""Supplementary evaluation: scenario slices and policy retrieval smoke benchmark."""
import json
from pathlib import Path
import joblib
import numpy as np
from .data import generate
from .network import FEATURES
from .train import metrics
from .rag import Retriever
def evaluate():
    root=Path(__file__).resolve().parents[1];bundle=joblib.load(root/"artifacts/model.joblib")
    test=generate().query("day >= 204").copy()
    median=np.maximum(0,bundle["models"]["median"].predict(test[FEATURES]))
    upper=np.maximum(median,bundle["models"]["upper"].predict(test[FEATURES]))+bundle["offset"]
    slices={}
    for name,mask in {"all":np.ones(len(test),dtype=bool),"rain_gt_0.55":test.rain>.55,
                       "traffic_gt_0.65":test.traffic>.65,"event":test.event==1,
                       "bus_priority":test.priority==1,"no_priority":test.priority==0}.items():
        mask=np.asarray(mask); slices[name]={"n":int(mask.sum()),**metrics(test.delay.to_numpy()[mask],median[mask],upper[mask])}
    examples=[("heavy rain slippery weather","P01"),("stadium event disruption","P04"),("transfers interchange waiting","P03"),
              ("upper estimate uncertainty","P05"),("peak traffic congestion","P02"),("clear weekend off peak","P06")]
    ret=Retriever();results=[]
    for query,target in examples:
        ids=[p["id"] for p in ret.retrieve(query)]
        results.append({"query":query,"expected":target,"retrieved":ids,"hit_at_3":target in ids})
    report={"slice_metrics":slices,"retrieval_examples":results,"retrieval_hit_at_3":sum(x["hit_at_3"] for x in results)/len(results),
            "note":"Small hand-authored retrieval smoke benchmark, not independent real-world RAG evaluation. LLM semantic quality not measured."}
    (root/"artifacts/evaluation.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
if __name__=="__main__":evaluate()
