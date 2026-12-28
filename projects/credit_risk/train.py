"""Credit risk classification with leakage controls, WoE/IV and rank diagnostics."""
import argparse
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_curve, precision_recall_curve
from projects.common import SEED, artifact_dir, report_dir, binary_metrics, write_json, style, save_figure
from projects.credit_risk.encoding import WoEEncoder

FEATURES=["annual_income","loan_amount","debt_to_income","credit_history_years",
          "delinquencies","utilization","installment_to_income"]

def generate_data(n=8000,seed=SEED):
    rng=np.random.default_rng(seed)
    income=np.clip(rng.lognormal(10.9,.55,n),12000,220000)
    loan=np.clip(rng.lognormal(9.65,.65,n),1500,85000)
    dti=np.clip(rng.beta(2,5,n)*.95,.015,.85)
    history=np.clip(rng.gamma(2,4,n),.5,35)
    late=rng.poisson(.55,n)
    utilization=np.clip(rng.beta(2.2,2.8,n),.01,.99)
    installment=loan*(.035+.015*dti)/(income/12)
    logit=-3.0+3.0*dti+2.1*utilization+.55*late-.06*history+1.9*installment+.55*(dti>.5)
    probability=1/(1+np.exp(-logit))
    target=rng.binomial(1,probability)
    df=pd.DataFrame(dict(annual_income=income,loan_amount=loan,debt_to_income=dti,
                         credit_history_years=history,delinquencies=late,utilization=utilization,
                         installment_to_income=installment,default=target))
    # Outcome-dependent field intentionally included to demonstrate why it is excluded.
    df["post_default_recovery"]=np.where(target==1,rng.uniform(0,.5,n),1.0)
    df.loc[rng.random(n)<.02,"utilization"]=np.nan
    return df

def train(seed=SEED):
    df=generate_data(seed=seed); X,y=df[FEATURES],df.default
    xd,xt,yd,yt=train_test_split(X,y,test_size=.2,stratify=y,random_state=seed)
    xa,xv,ya,yv=train_test_split(xd,yd,test_size=.25,stratify=yd,random_state=seed)
    candidates={
        "prior_baseline":Pipeline([("impute",SimpleImputer()),("model",DummyClassifier(strategy="prior"))]),
        "woe_logistic":Pipeline([("woe",WoEEncoder()),("model",LogisticRegression(C=.6,max_iter=500))]),
        "gradient_boosting":Pipeline([("impute",SimpleImputer(strategy="median")),
                                     ("model",HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=9,
                                                                            l2_regularization=4,random_state=seed))])
    }
    scores={}
    for name,pipe in candidates.items():
        pipe.fit(xa,ya)
        scores[name]=binary_metrics(yv,pipe.predict_proba(xv)[:,1])
    winner=max(scores,key=lambda name:scores[name]["roc_auc"])
    final=candidates[winner].fit(xd,yd)
    p=final.predict_proba(xt)[:,1]
    metrics=binary_metrics(yt,p)
    woe=WoEEncoder().fit(xd,yd)
    rank=pd.DataFrame({"p":p,"y":yt.to_numpy()})
    rank["decile"]=pd.qcut(rank.p.rank(method="first"),10,labels=False)+1
    table=rank.groupby("decile").agg(count=("y","size"),observed_default_rate=("y","mean"),
                                     mean_score=("p","mean")).reset_index()
    result={"dataset":"synthetic lending records; not real financial data","seed":seed,
            "split":{"train":len(xa),"validation":len(xv),"test":len(xt)},
            "default_rate":float(y.mean()),"features":FEATURES,
            "excluded_leakage_fields":["post_default_recovery"],
            "validation":scores,"selected_model":winner,"held_out_test":metrics,
            "training_information_value":woe.iv_,"test_risk_deciles":table.to_dict("records")}
    ad,rd=artifact_dir("credit_risk"),report_dir("credit_risk")
    joblib.dump(final,ad/"model.joblib"); write_json(rd/"metrics.json",result)
    style(); fig,ax=plt.subplots(1,3,figsize=(15,4.5))
    fpr,tpr,_=roc_curve(yt,p); ax[0].plot(fpr,tpr,color="#187a8c",label=f"AUC {metrics['roc_auc']:.3f}")
    ax[0].plot([0,1],[0,1],"--",color="#94a3b8"); ax[0].legend(); ax[0].set(title="ROC curve",xlabel="False positive rate",ylabel="True positive rate")
    pr,re,_=precision_recall_curve(yt,p); ax[1].plot(re,pr,color="#335c81")
    ax[1].axhline(yt.mean(),ls="--",color="#94a3b8"); ax[1].set(title="Precision–recall",xlabel="Recall",ylabel="Precision")
    ax[2].bar(table.decile,table.observed_default_rate,color="#187a8c",label="Observed")
    ax[2].plot(table.decile,table.mean_score,"o-",color="#e09d49",label="Predicted")
    ax[2].legend(); ax[2].set(title="Risk rank ordering",xlabel="Risk decile (low → high)",ylabel="Default fraction")
    save_figure(fig,rd/"evaluation.png")
    print("Credit risk:",winner,{"roc_auc":metrics["roc_auc"],"ks":metrics["ks"],"gini":metrics["gini"]})
    return result

def predict(record,model=None):
    if set(record)!=set(FEATURES): raise ValueError("Record must match documented schema.")
    record={k:float(v) if v is not None else None for k,v in record.items()}
    for k,v in record.items():
        if v is None and k=="utilization": continue
        if v is None or not np.isfinite(float(v)) or float(v)<0: raise ValueError(f"Invalid {k}")
    if record["annual_income"]<=0 or record["debt_to_income"]>1 or (record["utilization"] is not None and record["utilization"]>1):
        raise ValueError("Invalid income or ratio.")
    if model is None: model=joblib.load(artifact_dir("credit_risk")/"model.joblib")
    row=pd.DataFrame([record],columns=FEATURES).astype(float)
    return float(model.predict_proba(row)[0,1])

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predict-example",action="store_true")
    args=parser.parse_args()
    if args.predict_example:
        print({"simulated_default_probability":predict(dict(annual_income=60000,loan_amount=14000,
                debt_to_income=.28,credit_history_years=8,delinquencies=1,utilization=.4,installment_to_income=.105))})
    else: train()
