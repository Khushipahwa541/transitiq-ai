import json, math, os, unittest
from unittest.mock import patch, MagicMock
from pathlib import Path
from fastapi.testclient import TestClient
from transitiq.api import app
from transitiq.network import SCENARIOS,STATIONS,EDGES
from transitiq.planner import Planner
from transitiq.rag import Retriever,validate_llm,explain

ROOT=Path(__file__).resolve().parents[1]
P=Planner(ROOT/"artifacts/model.joblib")
CTX=SCENARIOS["Morning commute"]

class PlanningTests(unittest.TestCase):
    def test_all_pairs_connected(self):
        for a in STATIONS:
            for b in STATIONS:
                if a==b:continue
                routes=P.routes(a,b,CTX,.6)
                self.assertTrue(routes)
                for route in routes:
                    self.assertEqual(route["path"][0],a)
                    self.assertEqual(route["path"][-1],b)
                    self.assertEqual(len(route["path"]),len(set(route["path"])))
                    self.assertLessEqual(len(route["path"]),5)
                    self.assertTrue(all(k in EDGES for k in zip(route["path"],route["path"][1:])))
                    self.assertGreaterEqual(route["conservative"],route["median"])
                    self.assertGreaterEqual(route["median"],route["scheduled"])
    def test_risk_ranking(self):
        for risk in (0,.4,1):
            routes=P.routes("North Gate","Airport",SCENARIOS["Heavy rain"],risk)
            scores=[r["score"] for r in routes]
            self.assertEqual(scores,sorted(scores))
            for r in routes:
                self.assertAlmostEqual(r["score"],r["median"]+risk*(r["conservative"]-r["median"]),delta=.02)
    def test_invalid(self):
        with self.assertRaises(ValueError):P.routes("Airport","Airport",CTX)
        with self.assertRaises(ValueError):P.routes("Airport","Central",dict(CTX,rain=2))
        with self.assertRaises(ValueError):P.routes("Airport","Central",CTX,risk=-1)
    def test_travel_arithmetic(self):
        r=P.routes("North Gate","Airport",CTX)[0]
        self.assertAlmostEqual(r["scheduled"]+sum(s["delay"] for s in r["segments"]),r["median"],delta=.04)
        self.assertAlmostEqual(r["scheduled"]+sum(s["upper_delay"] for s in r["segments"]),r["conservative"],delta=.04)

class RagTests(unittest.TestCase):
    def test_retrieval(self):
        retriever=Retriever()
        for query,target in [("heavy rain slippery weather","P01"),("stadium event disruption","P04"),
                             ("transfers interchange waiting","P03"),("upper estimate uncertainty","P05"),
                             ("peak traffic congestion","P02"),("clear weekend off peak","P06")]:
            self.assertIn(target,[p["id"] for p in retriever.retrieve(query,k=3)])
    def test_validation(self):
        evidence=Retriever().retrieve("rain weather")
        valid={"summary":"Allow a buffer during rainy conditions.","citations":[evidence[0]["id"]]}
        self.assertEqual(validate_llm(valid,evidence)["mode"],"generative")
        for invalid in [dict(valid,citations=["P99"]),dict(valid,summary="Arrive in 5 minutes."),
                        dict(valid,summary="<script>bad</script>"),dict(valid,citations=[])]:
            with self.assertRaises(ValueError):validate_llm(invalid,evidence)
    def test_missing_llm_fallback(self):
        with patch.dict(os.environ,{"TRANSITIQ_LLM_URL":""}):
            result=explain(CTX,{},Retriever().retrieve("rain"),True)
        self.assertEqual(result["mode"],"deterministic")
        self.assertIn("not configured",result["note"])
    def test_llm_success_mocked(self):
        evidence=Retriever().retrieve("rain")
        content=json.dumps({"summary":"Rain may increase travel uncertainty.","citations":[evidence[0]["id"]]})
        response=MagicMock();response.status=200
        response.read.return_value=json.dumps({"choices":[{"message":{"content":content}}]}).encode()
        with patch.dict(os.environ,{"TRANSITIQ_LLM_URL":"http://localhost:9999/mock"}), patch("urllib.request.urlopen") as url:
            url.return_value.__enter__.return_value=response
            result=explain(CTX,{},evidence,True)
        self.assertEqual(result["mode"],"generative")
    def test_invalid_llm_fallback(self):
        evidence=Retriever().retrieve("rain")
        response=MagicMock();response.status=200;response.read.return_value=b'{}'
        with patch.dict(os.environ,{"TRANSITIQ_LLM_URL":"http://localhost:9999/mock"}), patch("urllib.request.urlopen") as url:
            url.return_value.__enter__.return_value=response
            self.assertEqual(explain(CTX,{},evidence,True)["mode"],"deterministic")

class ApiTests(unittest.TestCase):
    def test_api(self):
        with TestClient(app) as c:
            self.assertEqual(c.get("/health").status_code,200)
            self.assertEqual(c.get("/").status_code,200)
            self.assertEqual(c.get("/api/config").status_code,200)
            payload=dict(CTX,origin="North Gate",destination="Airport",risk=.6)
            r=c.post("/api/plan",json=payload)
            self.assertEqual(r.status_code,200)
            body=r.json();self.assertTrue(body["routes"]);self.assertTrue(body["evidence"])
            self.assertEqual(body["explanation"]["mode"],"deterministic")
            self.assertEqual(c.post("/api/plan",json=dict(payload,rain=1.5)).status_code,422)
            self.assertEqual(c.post("/api/plan",json=dict(payload,destination="North Gate")).status_code,400)
    def test_metrics_data(self):
        m=json.loads((ROOT/"artifacts/metrics.json").read_text())
        self.assertEqual(m["rows"],m["train_rows"]+m["calibration_rows"]+m["test_rows"])
        self.assertLess(m["ml_calibrated"]["mae_min"],m["baseline"]["mae_min"])

if __name__=="__main__":unittest.main()
