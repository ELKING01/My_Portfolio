"""Train a calibrated classifier on the bundled Wisconsin diagnostic research dataset."""
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve, confusion_matrix
from projects.common import SEED, artifact_dir, report_dir, binary_metrics, write_json, style, save_figure

def load_dataset():
    dataset=load_breast_cancer(as_frame=True)
    # sklearn labels 0=malignant and 1=benign; explicitly invert for positive class.
    return dataset.data, (dataset.target==0).astype(int)

def reference_summary(x):
    summary={}
    for name in x:
        a=x[name].to_numpy()
        edges=np.unique(np.quantile(a,[.1,.25,.5,.75,.9]))
        counts=np.bincount(np.searchsorted(edges,a,side="right"),minlength=len(edges)+1)
        summary[name]={"median":float(np.median(a)),"min":float(a.min()),"max":float(a.max()),
                       "q05":float(np.quantile(a,.05)),"q95":float(np.quantile(a,.95)),
                       "edges":edges.tolist(),"counts":counts.tolist()}
    return summary

def candidates(seed):
    return {
        "Calibrated logistic regression":CalibratedClassifierCV(
            Pipeline([("scale",StandardScaler()),("logistic",LogisticRegression(C=.4,max_iter=2000,random_state=seed))]),
            method="sigmoid",cv=3),
        "Calibrated random forest":CalibratedClassifierCV(RandomForestClassifier(
            n_estimators=200,min_samples_leaf=4,max_features="sqrt",random_state=seed,n_jobs=1),
            method="sigmoid",cv=3),
    }

def train(seed=SEED):
    X,y=load_dataset()
    xd,xt,yd,yt=train_test_split(X,y,test_size=.2,random_state=seed,stratify=y)
    xa,xv,ya,yv=train_test_split(xd,yd,test_size=.25,random_state=seed,stratify=yd)
    models=candidates(seed); validation={}
    for name,model in models.items():
        model.fit(xa,ya); validation[name]=binary_metrics(yv,model.predict_proba(xv)[:,1])
    selected=max(validation,key=lambda name:validation[name]["roc_auc"])
    model=models[selected].fit(xd,yd)
    scores=model.predict_proba(xt)[:,1]; test=binary_metrics(yt,scores)
    reference=reference_summary(xd)
    # De-identified public research feature vectors only; no names or identifiers.
    demo=xt.reset_index(drop=True).to_dict("records")
    examples=[{"name":"Public example A","features":xt.loc[yt[yt==0].index[0]].to_dict()},
              {"name":"Public example B","features":xt.loc[yt[yt==1].index[0]].to_dict()}]
    result={"dataset":"Wisconsin Breast Cancer Diagnostic (WDBC), bundled in scikit-learn",
            "intended_use":"Offline research demonstration, not a medical device or clinical decision system",
            "seed":seed,"positive_label":"malignant research label","selected_model":selected,
            "split":{"train":len(xa),"validation":len(xv),"test":len(xt),"final_development":len(xd)},
            "validation":validation,"held_out_test":test,
            "test_positive":int(yt.sum()),"feature_count":len(X.columns),
            "limitations":["Small single-source dataset; no external clinical validation",
                           "Predicts dataset labels from precomputed features, not raw medical images",
                           "Calibration and drift thresholds are illustrative; no clinical utility established"]}
    ad,rd=artifact_dir("medscope"),report_dir("medscope")
    joblib.dump({"model":model,"features":list(X.columns),"reference":reference,"metrics":result,
                 "examples":examples,"demo":demo},ad/"model.joblib")
    write_json(rd/"metrics.json",result)
    style(); fig,ax=plt.subplots(1,3,figsize=(14,4.4))
    fpr,tpr,_=roc_curve(yt,scores); ax[0].plot(fpr,tpr,color="#087f8c",label=f"AUC {test['roc_auc']:.3f}")
    ax[0].plot([0,1],[0,1],"--",color="#94a3b8"); ax[0].set(xlabel="False positive fraction",ylabel="True positive fraction",title="Held-out ROC"); ax[0].legend()
    frac,mean=calibration_curve(yt,scores,n_bins=5,strategy="quantile")
    ax[1].plot(mean,frac,"o-",color="#087f8c"); ax[1].plot([0,1],[0,1],"--",color="#94a3b8")
    ax[1].set(xlabel="Estimated probability",ylabel="Observed label frequency",title="Calibration (5 bins)")
    cm=confusion_matrix(yt,scores>=.5); ax[2].imshow(cm,cmap="Blues")
    ax[2].set(xticks=[0,1],yticks=[0,1],xticklabels=["Benign","Malignant"],yticklabels=["Benign","Malignant"],title="Research-label confusion",xlabel="Predicted",ylabel="Actual")
    for i in range(2):
        for j in range(2): ax[2].text(j,i,cm[i,j],ha="center",va="center",color="white" if cm[i,j]>cm.max()/2 else "#0f172a")
    save_figure(fig,rd/"evaluation.png")
    print("MedScope:",selected,{"accuracy":test["accuracy"],"roc_auc":test["roc_auc"],"brier":test["brier"]},flush=True)
    return result

if __name__=="__main__": train()
