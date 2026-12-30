"""ML inference, bounded simple-path enumeration and risk-aware route ranking."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from .network import EDGES,STATIONS,FEATURES

def validate_context(context):
    try:
        hour,weekday,event=(context[x] for x in ("hour","weekday","event"))
        rain,traffic=(float(context[x]) for x in ("rain","traffic"))
        if hour not in range(24) or weekday not in range(7) or event not in (0,1):
            raise ValueError("hour 0-23, weekday 0-6, event 0 or 1 required")
        if not (0<=rain<=1 and 0<=traffic<=1):raise ValueError("rain and traffic must be 0-1")
    except (KeyError,TypeError,OverflowError) as e:raise ValueError("invalid context") from e
    return dict(hour=int(hour),weekday=int(weekday),event=int(event),rain=rain,traffic=traffic)

class Planner:
    def __init__(self,model_path):
        # Never load arbitrary/untrusted joblib artifacts.
        self.bundle=joblib.load(Path(model_path))
        if self.bundle["features"]!=FEATURES:raise RuntimeError("Model/schema mismatch; retrain.")
    def infer_edges(self,context):
        context=validate_context(context)
        keys=list(EDGES)
        x=pd.DataFrame([dict(EDGES[k],**context) for k in keys])[FEATURES]
        med=np.maximum(0.,self.bundle["models"]["median"].predict(x))
        upper=np.maximum(med,self.bundle["models"]["upper"].predict(x))+self.bundle["offset"]
        return {k:{"median_delay":float(m),"upper_delay":float(u),**EDGES[k]}
                for k,m,u in zip(keys,med,upper)}
    def routes(self,origin,destination,context,risk=.6):
        if origin not in STATIONS or destination not in STATIONS or origin==destination:
            raise ValueError("Choose two distinct known stations.")
        if not 0<=risk<=1:raise ValueError("Risk aversion must be 0-1.")
        predicted=self.infer_edges(context)
        candidates=[]
        def dfs(path):
            if path[-1]==destination:
                segments=[predicted[(u,v)] for u,v in zip(path,path[1:])]
                transfer=3*(len(path)-2)
                scheduled=sum(e["scheduled_min"] for e in segments)+transfer
                median=scheduled+sum(e["median_delay"] for e in segments)
                upper=scheduled+sum(e["upper_delay"] for e in segments)
                candidates.append({"id":" > ".join(path),"path":path,"scheduled":round(scheduled,2),
                    "median":round(median,2),"conservative":round(upper,2),
                    "transfers":len(path)-2,"score":round(median+risk*(upper-median),2),
                    "segments":[{"from":u,"to":v,"scheduled":e["scheduled_min"],
                                 "delay":round(e["median_delay"],2),"upper_delay":round(e["upper_delay"],2),
                                 "priority":e["priority"]} for u,v,e in zip(path,path[1:],segments)]})
                return
            if len(path)>=5:return
            for u,v in predicted:
                if u==path[-1] and v not in path:dfs(path+[v])
        dfs([origin])
        if not candidates:raise ValueError("No route found within four links.")
        return sorted(candidates,key=lambda r:(r["score"],r["median"],r["id"]))
