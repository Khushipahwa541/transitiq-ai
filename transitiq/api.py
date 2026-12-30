"""FastAPI application. Runs offline by default; optional server-side LLM."""
from functools import lru_cache
from pathlib import Path
import json, time
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from .network import STATIONS,LINKS,SCENARIOS
from .planner import Planner
from .rag import Retriever, query_for, explain

ROOT=Path(__file__).resolve().parents[1]
app=FastAPI(title="TransitIQ AI",version="1.0.0",description="Fictional transit decision support.")
retriever=Retriever()
@lru_cache(maxsize=1)
def planner():return Planner(ROOT/"artifacts/model.joblib")

class PlanRequest(BaseModel):
    origin:str=Field(max_length=40)
    destination:str=Field(max_length=40)
    hour:int=Field(ge=0,le=23)
    weekday:int=Field(ge=0,le=6)
    rain:float=Field(ge=0,le=1)
    traffic:float=Field(ge=0,le=1)
    event:int=Field(ge=0,le=1)
    risk:float=Field(default=.6,ge=0,le=1)
    use_llm:bool=False

@app.get("/")
def index():return FileResponse(ROOT/"web/index.html")
@app.get("/health")
def health():
    planner()
    return {"status":"ok","dataset":"synthetic"}
@app.get("/api/config")
def config():
    return {"stations":STATIONS,"links":LINKS,"scenarios":SCENARIOS,
            "metrics":json.loads((ROOT/"artifacts/metrics.json").read_text())}
@app.post("/api/plan")
def plan(req:PlanRequest):
    start=time.perf_counter()
    ctx={x:getattr(req,x) for x in ("hour","weekday","rain","traffic","event")}
    try:routes=planner().routes(req.origin,req.destination,ctx,req.risk)
    except ValueError as e:raise HTTPException(status_code=400,detail=str(e))
    evidence=retriever.retrieve(query_for(ctx,routes[0]))
    explanation=explain(ctx,routes[0],evidence,req.use_llm)
    return {"routes":routes[:8],"candidate_count":len(routes),"evidence":evidence,"explanation":explanation,
            "latency_ms":round((time.perf_counter()-start)*1000,1),"scenario":ctx}
