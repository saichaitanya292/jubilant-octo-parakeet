#!/usr/bin/env python3
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix, balanced_accuracy_score

WINDOW = "60s"
SEED = 42
P_FEATURES = ["TRUN","TSLPI","TSLPU","NICE","PRI","RTPR","CPUNR","EXC","CPU"]
M_FEATURES = ["MINFLT","MAJFLT","VSTEXT","VSIZE","RSIZE","VGROW","RGROW","MEM"]
D_FEATURES = ["RDDSK","WRDSK","WCANCL","DSK"]

def load(path, cols):
    df = pd.read_csv(path, encoding="utf-8-sig")
    df["datetime"] = pd.to_datetime(df["ts"], unit="s", utc=True)
    df = df.sort_values("datetime")
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def aggregate(df, cols, prefix):
    x = df.set_index("datetime")[cols].resample(WINDOW).agg(["mean","std","min","max"])
    x.columns = [f"{prefix}_{a}_{b}" for a,b in x.columns]
    return x

def labels(df):
    return pd.to_numeric(df.set_index("datetime")["label"], errors="coerce").resample(WINDOW).max()

def main(data_dir, output):
    d = Path(data_dir)
    p = load(d/"Linux_process_1.csv", P_FEATURES)
    m = load(d/"linux_memory1.csv", M_FEATURES)
    k = load(d/"linux_disk_1.csv", D_FEATURES)
    P, M, D = aggregate(p,P_FEATURES,"process"), aggregate(m,M_FEATURES,"memory"), aggregate(k,D_FEATURES,"disk")
    X = P.join(M, how="outer").join(D, how="outer")
    X["has_process"] = X[P.columns].notna().any(axis=1).astype(int)
    X["has_memory"] = X[M.columns].notna().any(axis=1).astype(int)
    X["has_disk"] = X[D.columns].notna().any(axis=1).astype(int)
    X = X.replace([np.inf,-np.inf],np.nan).fillna(X.median(numeric_only=True))
    yl = pd.concat([labels(p),labels(m),labels(k)],axis=1)
    yl.columns=["process","memory","disk"]
    y = yl.max(axis=1).fillna(0).astype(int)
    idx=X.index.intersection(y.index); X,y=X.loc[idx],y.loc[idx]
    split=int(len(X)*0.70); Xtr,Xte=X.iloc[:split],X.iloc[split:]; ytr,yte=y.iloc[:split],y.iloc[split:]
    scaler=RobustScaler(); A=scaler.fit_transform(Xtr); B=scaler.transform(Xte)
    normal=ytr.to_numpy()==0
    model=IsolationForest(n_estimators=300,contamination="auto",random_state=SEED,n_jobs=-1).fit(A[normal])
    train_scores=-model.score_samples(A[normal]); threshold=float(np.quantile(train_scores,0.95))
    scores=-model.score_samples(B); pred=(scores>threshold).astype(int)
    cm=confusion_matrix(yte,pred).tolist()
    out={"window":WINDOW,"train_rows":len(Xtr),"test_rows":len(Xte),"threshold":threshold,
         "balanced_accuracy":balanced_accuracy_score(yte,pred),"precision":precision_score(yte,pred,zero_division=0),
         "recall":recall_score(yte,pred,zero_division=0),"f1":f1_score(yte,pred,zero_division=0),"confusion_matrix":cm}
    Path(output).parent.mkdir(parents=True,exist_ok=True); Path(output).write_text(json.dumps(out,indent=2))
    print(json.dumps(out,indent=2))

if __name__ == "__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--data-dir",default="data"); ap.add_argument("--output",default="results/exp2_metrics.json")
    a=ap.parse_args(); main(a.data_dir,a.output)
