"""Reproducible regression experiment on simulated insurance records."""
import argparse
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from projects.common import SEED, artifact_dir, report_dir, regression_metrics, write_json, style, save_figure

NUM = ["age", "bmi", "dependents", "chronic_conditions", "prior_claims"]
CAT = ["plan", "region"]
FEATURES = NUM + CAT

def generate_data(n=6000, seed=SEED):
    """Fictional pricing mechanism; not real insurers' rates or patient records."""
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 70, n)
    bmi = np.clip(rng.normal(27, 5, n), 17, 49)
    dep = rng.integers(0, 5, n)
    chronic = rng.binomial(3, np.clip(.07 + .004*(age-18), .07, .40))
    claims = rng.poisson(.25 + .35*chronic + (age-18)/110)
    plan = rng.choice(["basic", "standard", "extended"], n, p=[.36,.46,.18])
    region = rng.choice(["north", "south", "east", "west"], n)
    plan_effect = pd.Series(plan).map({"basic":0, "standard":850, "extended":2100}).to_numpy()
    region_effect = pd.Series(region).map({"north":180, "south":0, "east":-140, "west":300}).to_numpy()
    risk = 750+18*age+1.25*(age-18)**2+36*np.maximum(bmi-23,0)**1.4+260*dep+680*chronic+340*claims
    premium = np.maximum(350, risk+plan_effect+region_effect+((age>50)&(chronic>0))*480+
                         rng.normal(0, 350+160*chronic,n))
    frame = pd.DataFrame(dict(age=age,bmi=bmi,dependents=dep,chronic_conditions=chronic,
                              prior_claims=claims,plan=plan,region=region,annual_premium=premium.round(2)))
    for col in ("bmi","prior_claims","region"):
        frame.loc[rng.random(n)<.025,col] = np.nan
    return frame

def preprocess():
    return ColumnTransformer([
        ("numeric",Pipeline([("impute",SimpleImputer(strategy="median")),("scale",StandardScaler())]),NUM),
        ("categorical",Pipeline([("impute",SimpleImputer(strategy="most_frequent")),
                                ("encode",OneHotEncoder(handle_unknown="ignore",sparse_output=False))]),CAT),
    ])

def train(seed=SEED):
    df=generate_data(seed=seed)
    x,y=df[FEATURES],df.annual_premium
    xd,xt,yd,yt=train_test_split(x,y,test_size=.2,random_state=seed)
    xa,xv,ya,yv=train_test_split(xd,yd,test_size=.25,random_state=seed)
    candidates={
        "median_baseline":DummyRegressor(strategy="median"),
        "ridge":Ridge(alpha=10),
        "gradient_boosting":HistGradientBoostingRegressor(max_iter=180,learning_rate=.07,
                                                         max_leaf_nodes=19,l2_regularization=2,random_state=seed),
    }
    scores={}
    for name,est in candidates.items():
        pipe=Pipeline([("preprocess",preprocess()),("model",est)])
        pipe.fit(xa,ya)
        scores[name]=regression_metrics(yv,pipe.predict(xv))
    winner=min(scores,key=lambda key:scores[key]["mae"])
    final=Pipeline([("preprocess",preprocess()),("model",candidates[winner])]).fit(xd,yd)
    pred=final.predict(xt)
    test=regression_metrics(yt,pred)
    segment={}
    for label, mask in {"age_18_34":xt.age<35, "age_35_49":xt.age.between(35,49),
                        "age_50_plus":xt.age>=50}.items():
        segment[label]={"n":int(mask.sum()),**regression_metrics(yt[mask],pred[mask.to_numpy()])}
    result={"dataset":"seeded synthetic insurance records; fictional currency units",
            "seed":seed,"split":{"train":len(xa),"validation":len(xv),"test":len(xt)},
            "missing_values":df.isna().sum().to_dict(),"validation":scores,
            "selected_model":winner,"held_out_test":test,"age_segment_errors":segment}
    ad,rd=artifact_dir("premium"),report_dir("premium")
    joblib.dump(final,ad/"model.joblib")
    write_json(rd/"metrics.json",result)
    style()
    fig,ax=plt.subplots(1,2,figsize=(12,4.8))
    ax[0].scatter(yt,pred,c="#187a8c",s=10,alpha=.38)
    lim=[min(yt.min(),pred.min()),max(yt.max(),pred.max())]
    ax[0].plot(lim,lim,"--",color="#64748b"); ax[0].set(xlabel="Simulated premium",ylabel="Prediction",title="Held-out predictions")
    ax[1].scatter(pred,yt-pred,s=10,alpha=.35,c="#335c81"); ax[1].axhline(0,ls="--",color="#64748b")
    ax[1].set(xlabel="Prediction",ylabel="Actual − predicted",title="Residual diagnostics")
    save_figure(fig,rd/"evaluation.png")
    print("Premium:",winner,test)
    return result

def predict(record, model=None):
    if set(record)!=set(FEATURES):
        raise ValueError("Record must contain exactly the documented features.")
    for key in NUM:
        val=record[key]
        if val is not None and (not np.isfinite(float(val)) or float(val)<0):
            raise ValueError(f"Invalid {key}")
    if record["age"] is None or not 18<=float(record["age"])<=69:
        raise ValueError("Age must be 18–69 for this simulation.")
    if record["plan"] not in ["basic","standard","extended"]:
        raise ValueError("Unknown plan")
    if record["region"] not in ["north","south","east","west",None]:
        raise ValueError("Unknown region")
    if model is None:
        model=joblib.load(artifact_dir("premium")/"model.joblib")
    frame=pd.DataFrame([record],columns=FEATURES)
    for col in NUM: frame[col]=pd.to_numeric(frame[col])
    for col in CAT: frame[col]=frame[col].replace({None:np.nan})
    return round(float(model.predict(frame)[0]),2)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predict-example",action="store_true")
    args=parser.parse_args()
    if args.predict_example:
        print({"fictional_annual_premium":predict(dict(age=39,bmi=26,dependents=2,chronic_conditions=0,
                                                      prior_claims=1,plan="standard",region="east"))})
    else: train()
