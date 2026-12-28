"""Training-only quantile weight-of-evidence encoding."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

class WoEEncoder(BaseEstimator,TransformerMixin):
    def __init__(self,n_bins=6,smoothing=.5):
        self.n_bins=n_bins
        self.smoothing=smoothing

    @staticmethod
    def _bin(values,edges):
        values=np.asarray(values,dtype=float)
        return np.where(np.isnan(values),len(edges)+1,np.searchsorted(edges,values,side="right"))

    def fit(self,X,y):
        X=pd.DataFrame(X).astype(float); y=np.asarray(y)
        self.columns_=list(X.columns); self.edges_={}; self.weights_={}; self.iv_={}
        for col in self.columns_:
            values=X[col].to_numpy()
            finite=values[np.isfinite(values)]
            if not len(finite): raise ValueError(f"All missing: {col}")
            edges=np.unique(np.quantile(finite,np.linspace(0,1,self.n_bins+1)[1:-1]))
            bins=self._bin(values,edges); k=len(edges)+2
            good=np.bincount(bins[y==0],minlength=k)+self.smoothing
            bad=np.bincount(bins[y==1],minlength=k)+self.smoothing
            pg,pb=good/good.sum(),bad/bad.sum()
            w=np.log(pg/pb)
            self.edges_[col]=edges; self.weights_[col]=w
            self.iv_[col]=float(np.sum((pg-pb)*w))
        return self

    def transform(self,X):
        X=pd.DataFrame(X)[self.columns_]
        return np.column_stack([self.weights_[c][self._bin(X[c],self.edges_[c])] for c in self.columns_])
