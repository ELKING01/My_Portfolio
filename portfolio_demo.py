"""A local inference playground for the three course-topic reconstructions."""
from io import BytesIO
from pathlib import Path
import json
import joblib
import numpy as np
from PIL import Image, UnidentifiedImageError
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from projects.common import ROOT, artifact_dir, report_dir
from projects.premium.train import predict as premium_predict
from projects.credit_risk.train import predict as credit_predict
from projects.car_damage.cnn import CNN
from projects.car_damage.data import CLASSES, SIZE, preprocess

class Record(BaseModel):
    features: dict

def create_app():
    premium=joblib.load(artifact_dir("premium")/"model.joblib")
    credit=joblib.load(artifact_dir("credit_risk")/"model.joblib")
    car=CNN.load(artifact_dir("car_damage")/"cnn.npz")
    app=FastAPI(title="ML Portfolio Playground",description="Synthetic-data demonstrations only.")
    @app.get("/",include_in_schema=False)
    def index(): return FileResponse(ROOT/"playground.html")

    @app.get("/api/results")
    def results():
        return {key:json.loads((report_dir(key)/"metrics.json").read_text())["held_out_test"]
                for key in ("premium","credit_risk","car_damage")}

    @app.post("/api/premium")
    def estimate(record:Record):
        try: return {"simulated_annual_premium":premium_predict(record.features,premium)}
        except (ValueError,TypeError) as exc: raise HTTPException(422,str(exc)) from exc

    @app.post("/api/credit")
    def score(record:Record):
        try: return {"simulated_probability":credit_predict(record.features,credit)}
        except (ValueError,TypeError) as exc: raise HTTPException(422,str(exc)) from exc

    @app.get("/api/car/sample")
    def sample(): return FileResponse(report_dir("car_damage")/"sample_scratch.png")

    @app.post("/api/car")
    async def classify(image:UploadFile=File(...)):
        raw=await image.read(4_000_001)
        if len(raw)>4_000_000: raise HTTPException(413,"Image must be under 4 MB.")
        try:
            with Image.open(BytesIO(raw)) as im:
                if im.width*im.height>12_000_000: raise ValueError("Image too large")
                x=preprocess(np.asarray(im.convert("RGB").resize((SIZE,SIZE),Image.Resampling.LANCZOS)))[None]
        except (UnidentifiedImageError,Image.DecompressionBombError,OSError,ValueError) as exc:
            raise HTTPException(422,"Invalid or oversized image.") from exc
        p=car.predict_proba(x)[0]
        return {"class":CLASSES[int(p.argmax())],"scores":{name:float(v) for name,v in zip(CLASSES,p)}}
    return app
