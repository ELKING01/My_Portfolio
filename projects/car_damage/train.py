"""Train and evaluate a CNN using independent, procedurally generated image splits."""
import argparse
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from projects.common import SEED, artifact_dir, report_dir, write_json, style, save_figure
from projects.car_damage.data import CLASSES, SIZE, make_split, preprocess
from projects.car_damage.cnn import CNN

def train(seed=SEED,epochs=30):
    if epochs<1: raise ValueError("epochs must be positive")
    x,y=make_split(200,seed); xv,yv=make_split(45,seed+1); xt,yt=make_split(60,seed+2)
    xp,vp,tp=map(preprocess,[x,xv,xt])
    rng=np.random.default_rng(seed); model=CNN(seed)
    history=[]; best=float("inf"); best_params=None; best_epoch=0
    for epoch in range(epochs):
        indexes=rng.permutation(len(y)); losses=[]
        for i in range(0,len(y),32):
            ix=indexes[i:i+32]
            loss,g=model.loss_grads(xp[ix],y[ix]); model.update(g,lr=.0025)
            losses.append(loss)
        val=model.predict_proba(vp)
        vloss=float(-np.log(np.clip(val[np.arange(len(yv)),yv],1e-8,1)).mean())
        history.append({"epoch":epoch+1,"train_loss":float(np.mean(losses)),"validation_loss":vloss,
                        "validation_accuracy":float(accuracy_score(yv,val.argmax(axis=1)))})
        if vloss<best-1e-4:
            best=vloss; best_epoch=epoch+1; best_params={k:v.copy() for k,v in model.params.items()}
        if epoch+1-best_epoch>=8: break
        if (epoch+1)%5==0: print("Car CNN epoch",epoch+1,"val accuracy",history[-1]["validation_accuracy"],flush=True)
    model.params=best_params
    probability=model.predict_proba(tp); pred=probability.argmax(axis=1)
    cm=confusion_matrix(yt,pred,labels=list(range(4)))
    result={"dataset":"procedurally simulated vehicle panels; NOT real photographs",
            "seed":seed,"split":{"train":len(y),"validation":len(yv),"test":len(yt)},
            "classes":CLASSES,"selected_epoch":best_epoch,"history":history,
            "held_out_test":{"accuracy":accuracy_score(yt,pred),"macro_f1":f1_score(yt,pred,average="macro"),
                             "confusion_matrix":cm,"per_class":classification_report(yt,pred,target_names=CLASSES,output_dict=True,zero_division=0)},
            "majority_baseline":.25}
    rd,ad=report_dir("car_damage"),artifact_dir("car_damage"); model.save(ad/"cnn.npz")
    write_json(rd/"metrics.json",result)
    style(); fig,ax=plt.subplots(1,2,figsize=(11,4.6))
    ax[0].plot([h["epoch"] for h in history],[h["train_loss"] for h in history],label="Train",color="#335c81")
    ax[0].plot([h["epoch"] for h in history],[h["validation_loss"] for h in history],label="Validation",color="#e09d49")
    ax[0].axvline(best_epoch,color="#64748b",ls="--"); ax[0].legend(); ax[0].set(title="Learning curves",xlabel="Epoch",ylabel="Cross-entropy")
    ax[1].imshow(cm,cmap="Blues"); ax[1].set(xticks=range(4),yticks=range(4),xticklabels=CLASSES,yticklabels=CLASSES,
                                           xlabel="Predicted",ylabel="Actual",title="Synthetic test confusion matrix")
    for i in range(4):
        for j in range(4): ax[1].text(j,i,cm[i,j],ha="center",va="center",color="white" if cm[i,j]>cm.max()/2 else "#0f172a")
    save_figure(fig,rd/"evaluation.png")
    fig,axes=plt.subplots(4,5,figsize=(9,7))
    for c in range(4):
        for a,i in zip(axes[c],np.flatnonzero(yt==c)[:5]):
            a.imshow(xt[i]); a.set_title(f"{CLASSES[pred[i]]} {probability[i,pred[i]]:.0%}",fontsize=9); a.axis("off")
        axes[c,0].set_ylabel(CLASSES[c])
    fig.suptitle("Procedural panels — labels above are predictions",fontweight="bold")
    save_figure(fig,rd/"examples.png")
    Image.fromarray(xt[np.flatnonzero(yt==1)[0]]).save(rd/"sample_scratch.png")
    print("Car damage:",result["held_out_test"]["accuracy"],flush=True)
    return result

def predict(path,model=None):
    if model is None: model=CNN.load(artifact_dir("car_damage")/"cnn.npz")
    with Image.open(path) as image:
        x=preprocess(np.asarray(image.convert("RGB").resize((SIZE,SIZE),Image.Resampling.LANCZOS)))[None]
    p=model.predict_proba(x)[0]
    return {"class":CLASSES[int(p.argmax())],"scores":{name:float(score) for name,score in zip(CLASSES,p)},
            "scope":"Simulation only; not validated on real vehicle photos."}

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image"); parser.add_argument("--epochs",type=int,default=30)
    args=parser.parse_args()
    if args.image: print(predict(args.image))
    else: train(epochs=args.epochs)
