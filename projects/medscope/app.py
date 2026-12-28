"""Local FastAPI research dashboard. Run with uvicorn, bind to localhost only."""
from pathlib import Path
import os
import joblib
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from projects.common import artifact_dir, report_dir, json_default
from projects.medscope.service import Telemetry, infer, validate_record
import json

class PredictionRequest(BaseModel):
    features: dict[str,float]

class BatchRequest(BaseModel):
    scenario: str="reference"

def create_app(model_path=None, db_path=None):
    ad=artifact_dir("medscope")
    model_path=Path(model_path or ad/"model.joblib")
    if not model_path.exists():
        raise RuntimeError("Model not trained. Run python -m projects.medscope.train first.")
    bundle=joblib.load(model_path)
    store=Telemetry(db_path or os.environ.get("MEDSCOPE_DB",str(ad/"telemetry.sqlite3")))
    app=FastAPI(title="MedScope Research",version="1.0.0",description="Educational research prototype; no clinical use.")
    static=Path(__file__).parent/"static"
    app.mount("/assets",StaticFiles(directory=static),name="assets")

    @app.get("/",include_in_schema=False)
    def home(): return FileResponse(static/"index.html")

    @app.get("/api/health")
    def health(): return {"status":"ok","model":bundle["metrics"]["selected_model"],"research_only":True}

    @app.get("/api/meta")
    def meta():
        return {"features":bundle["features"],"reference":bundle["reference"],
                "examples":bundle["examples"],"metrics":json.loads(json.dumps(bundle["metrics"],default=json_default))}

    @app.get("/api/report")
    def report(): return FileResponse(report_dir("medscope")/"evaluation.png",media_type="image/png")

    @app.post("/api/predict")
    def predict(request:PredictionRequest):
        try:
            record=validate_record(request.features,bundle["features"])
            result=infer(bundle,record)
        except (ValueError,TypeError) as exc:
            raise HTTPException(422,detail=str(exc)) from exc
        store.log_many([(record,result,"interactive")])
        return result

    @app.get("/api/history")
    def history():
        return [{k:v for k,v in row.items() if k!="features"} for row in store.rows(12)]

    @app.get("/api/monitor")
    def monitor(): return store.monitor(bundle)

    @app.post("/api/demo-batch")
    def demo_batch(request:BatchRequest):
        if request.scenario not in ("reference","shifted"):
            raise HTTPException(422,detail="scenario must be reference or shifted")
        records=[]
        for original in bundle["demo"][:40]:
            record=original.copy()
            if request.scenario=="shifted":
                # Deliberate sensor/feature shift, NOT a clinical simulation.
                for feature in ("mean radius","mean texture","mean area","worst perimeter","worst area"):
                    record[feature]*=1.45
            result=infer(bundle,record,explain=False)
            records.append((record,result,request.scenario))
        store.log_many(records)
        return {"added":len(records),"scenario":request.scenario,**store.monitor(bundle)}

    @app.delete("/api/history")
    def reset():
        store.reset(); return {"cleared":True}

    return app
