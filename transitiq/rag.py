"""Small fictional policy corpus, TF-IDF retrieval, and optional constrained LLM synthesis."""
import json, os, re, urllib.request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

POLICIES = [
 {"id":"P01","title":"Rain operations","text":"Heavy rain and slippery roads can increase travel uncertainty. Prefer protected stops and allow extra time. Transit priority corridors may reduce traffic exposure.","tags":"rain weather heavy storm slippery"},
 {"id":"P02","title":"Congestion management","text":"At peak commuting hours and during congestion, dedicated bus lanes or priority corridors may reduce exposure to general traffic. Compare schedule and predicted travel time.","tags":"rush hour congestion traffic peak morning evening priority"},
 {"id":"P03","title":"Interchange planning","text":"Each transfer adds waiting and coordination risk. Prefer fewer interchanges when estimated arrival times are comparable; verify connecting services.","tags":"transfer connections interchange waiting route"},
 {"id":"P04","title":"Event disruption","text":"Large events may create localized congestion and unexpected queues. Check official travel advisories before departing and allow a buffer.","tags":"event stadium crowd disruption"},
 {"id":"P05","title":"Uncertainty-aware planning","text":"A segment-level upper delay estimate is not a guaranteed route arrival time. Summed upper estimates are a conservative planning heuristic, not a calibrated route percentile.","tags":"uncertainty upper risk buffer estimate prediction"},
 {"id":"P06","title":"Off-peak travel","text":"During low traffic and clear weather, scheduled travel time and fewer interchanges may be reasonable decision criteria. Verify service availability.","tags":"weekend clear low traffic off peak late night"},
]
class Retriever:
    def __init__(self):
        self.vec=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True)
        self.matrix=self.vec.fit_transform([p["title"]+" "+p["text"]+" "+p["tags"] for p in POLICIES])
    def retrieve(self,query,k=3):
        sim=cosine_similarity(self.vec.transform([query]),self.matrix)[0]
        indices=sorted(range(len(POLICIES)),key=lambda i:(-sim[i],POLICIES[i]["id"]))[:k]
        return [{**POLICIES[i],"similarity":round(float(sim[i]),4)} for i in indices if sim[i]>0]

def query_for(ctx,route):
    return " ".join(["heavy rain weather" if ctx["rain"]>.55 else "clear weather",
        "congestion rush hour priority" if ctx["traffic"]>.5 else "low traffic off peak",
        "stadium event disruption" if ctx["event"] else "",
        "transfer interchange" if route["transfers"] else "", "uncertainty upper risk"])

def fallback(route,evidence):
    hints={"P01":"Rain can increase travel uncertainty.","P02":"Congestion makes bus-priority corridors worth comparing.",
           "P03":"Interchanges add waiting and coordination risk.","P04":"Event disruption can create unexpected queues.",
           "P05":"The upper-delay budget is a heuristic, not a guaranteed arrival time.",
           "P06":"Off-peak travel may favor scheduled time and fewer transfers."}
    summary="This route minimizes the risk-adjusted score among the evaluated paths. "+" ".join(hints[p["id"]] for p in evidence)
    return {"mode":"deterministic","summary":summary,
            "citations":[p["id"] for p in evidence],"note":"Template explanation; no generative model was used."}

def validate_llm(value, evidence):
    if not isinstance(value,dict) or set(value)!={"summary","citations"}:raise ValueError("Unexpected schema")
    summary=value["summary"]; citations=value["citations"]
    if not isinstance(summary,str) or not 10<=len(summary)<=500 or re.search(r"\d|https?://|<|>",summary):raise ValueError("Unsafe or unsupported summary format")
    if (not isinstance(citations,list) or not citations or len(citations)>3 or
        not all(isinstance(c,str) and c in {p["id"] for p in evidence} for c in citations) or len(set(citations))!=len(citations)):
        raise ValueError("Unknown or repeated citations")
    return {"mode":"generative","summary":summary,"citations":citations,
            "note":"Model-written rationale; citation IDs validated, not full semantic entailment."}

def explain(ctx,route,evidence,use_llm=False):
    result=fallback(route,evidence)
    # Endpoint is operator-defined server-side; no user-provided URL or key.
    url=os.getenv("TRANSITIQ_LLM_URL")
    if not use_llm:return result
    if not url:
        return {**result,"note":"LLM not configured; deterministic explanation shown."}
    system=("You explain a fictional transit planner. Use ONLY supplied scenario, route facts and policy excerpts. "
            "Do not add facts, promises, numbers, links or advice beyond context. Do not change the route. "
            "Return only JSON with keys summary (short paragraph without digits) and citations (list of supplied policy IDs).")
    payload={"model":os.getenv("TRANSITIQ_LLM_MODEL","local-model"),"temperature":0.1,
             "messages":[{"role":"system","content":system},{"role":"user","content":json.dumps({"scenario":ctx,"route":route,"evidence":evidence})}]}
    try:
        headers={"Content-Type":"application/json"}
        if os.getenv("TRANSITIQ_LLM_KEY"):headers["Authorization"]="Bearer "+os.environ["TRANSITIQ_LLM_KEY"]
        req=urllib.request.Request(url,data=json.dumps(payload).encode(),headers=headers,method="POST")
        with urllib.request.urlopen(req,timeout=20) as response:
            if response.status!=200:raise ValueError("LLM unavailable")
            body=json.loads(response.read(256_000))
        generated=json.loads(body["choices"][0]["message"]["content"])
        return validate_llm(generated,evidence)
    except Exception:
        return {**result,"note":"LLM response unavailable or failed validation; deterministic explanation shown."}
