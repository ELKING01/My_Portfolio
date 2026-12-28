"""Inference, local research telemetry and distribution-shift calculations."""
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

def validate_record(record,features):
    if set(record)!=set(features):
        missing=sorted(set(features)-set(record)); extra=sorted(set(record)-set(features))
        raise ValueError(f"Unexpected feature schema. Missing: {missing}; extra: {extra}")
    result={k:float(record[k]) for k in features}
    if any(not np.isfinite(v) or v<0 or v>1e7 for v in result.values()):
        raise ValueError("All feature values must be finite, non-negative numbers below 10 million.")
    return result

def infer(bundle,record,explain=True):
    record=validate_record(record,bundle["features"]); ref=bundle["reference"]
    frame=pd.DataFrame([record],columns=bundle["features"])
    prob=float(bundle["model"].predict_proba(frame)[0,1])
    outliers=[k for k,v in record.items() if v<ref[k]["min"] or v>ref[k]["max"]]
    ambiguous=.35<=prob<=.65
    explanation=[]
    if explain:
        features=bundle["features"]
        varied=np.tile(frame.to_numpy(),(len(features),1))
        for i,k in enumerate(features): varied[i,i]=ref[k]["median"]
        counter=bundle["model"].predict_proba(pd.DataFrame(varied,columns=features))[:,1]
        explanation=sorted([{"feature":k,"score_change":prob-float(counter[i])}
                            for i,k in enumerate(features)],key=lambda a:abs(a["score_change"]),reverse=True)[:6]
    return {"score":prob,"predicted_research_label":"malignant" if prob>=.5 else "benign",
            "review_flag":bool(ambiguous or outliers),"uncertain_score":ambiguous,
            "outside_reference_range":outliers,"sensitivity":explanation}

def psi(reference_counts,observed_counts):
    """Population stability index with 0.5-count smoothing in every bin."""
    a=np.asarray(reference_counts,dtype=float)+.5; b=np.asarray(observed_counts,dtype=float)+.5
    a/=a.sum(); b/=b.sum()
    return float(np.sum((b-a)*np.log(b/a)))

class Telemetry:
    def __init__(self,path):
        self.path=Path(path); self.path.parent.mkdir(parents=True,exist_ok=True)
        with self.connect() as con:
            con.execute("""CREATE TABLE IF NOT EXISTS predictions (
                        id INTEGER PRIMARY KEY, created_at TEXT NOT NULL, source TEXT NOT NULL,
                        score REAL NOT NULL, review INTEGER NOT NULL, features TEXT NOT NULL)""")

    def connect(self):
        con=sqlite3.connect(self.path,timeout=10); con.row_factory=sqlite3.Row; return con

    def log_many(self,records):
        now=datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self.connect() as con:
            con.executemany("INSERT INTO predictions(created_at,source,score,review,features) VALUES(?,?,?,?,?)",
                            [(now,source,result["score"],int(result["review_flag"]),json.dumps(record,allow_nan=False))
                             for record,result,source in records])

    def rows(self,limit=500):
        with self.connect() as con:
            return [dict(r) for r in con.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT ?",(limit,))]

    def monitor(self,bundle):
        rows=self.rows(); n=len(rows)
        columns=[]
        if n>=25:
            x=pd.DataFrame([json.loads(r["features"]) for r in rows])
            for k,ref in bundle["reference"].items():
                bins=np.searchsorted(ref["edges"],x[k],side="right")
                observed=np.bincount(bins,minlength=len(ref["counts"]))
                columns.append({"feature":k,"psi":psi(ref["counts"],observed)})
            columns.sort(key=lambda item:item["psi"],reverse=True)
        return {"sample_count":n,"review_count":sum(r["review"] for r in rows),
                "mean_score":float(np.mean([r["score"] for r in rows])) if rows else None,
                "shifted_features":sum(c["psi"]>=.2 for c in columns),"features":columns,
                "sources":{k:sum(r["source"]==k for r in rows) for k in sorted({r["source"] for r in rows})},
                "min_samples":25,"psi_flag_threshold":.2,"window_limit":500}

    def reset(self):
        with self.connect() as con: con.execute("DELETE FROM predictions")
