#!/usr/bin/env python3
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler
from sklearn.decomposition import PCA
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score, recall_score, f1_score

WINDOW="60s"; SEED=42
P_FEATURES=["TRUN","TSLPI","TSLPU","NICE","PRI","RTPR","CPUNR","EXC","CPU"]
M_FEATURES=["MINFLT","MAJFLT","VSTEXT","VSIZE","RSIZE","VGROW","RGROW","MEM"]
D_FEATURES=["RDDSK","WRDSK","WCANCL","DSK"]

def load(path, features):
    df=pd.read_csv(path,encoding="utf-8-sig"); df["datetime"]=pd.to_datetime(df["ts"],unit="s",utc=True)
    for c in features: df[c]=pd.to_numeric(df[c],errors="coerce")
    return df

def pid_windows(df, features, prefix):
    t=df.copy(); t["window"]=t["datetime"].dt.floor(WINDOW); g=t.groupby(["PID","window"])
    mean=g[features].mean(); std=g[features].std(); mean.columns=[f"{prefix}_{c}_mean" for c in features]; std.columns=[f"{prefix}_{c}_std" for c in features]
    return pd.concat([mean,std,g.size().rename(f"{prefix}_observations")],axis=1)

def main(data_dir, output_dir):
    d=Path(data_dir); out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    p=load(d/"Linux_process_1.csv",P_FEATURES); m=load(d/"linux_memory1.csv",M_FEATURES); k=load(d/"linux_disk_1.csv",D_FEATURES)
    P=pid_windows(p,P_FEATURES,"process"); M=pid_windows(m,M_FEATURES,"memory"); D=pid_windows(k,D_FEATURES,"disk")
    x=P.join(M,how="outer").join(D,how="outer")
    for name,block in [("process",P),("memory",M),("disk",D)]: x[f"has_{name}"]=x[block.columns].notna().any(axis=1).astype(int)
    x=x.sort_index(level=["PID","window"]); base=[c for c in x.columns if not c.startswith("has_")]
    for c in base:
        x[f"{c}_delta"]=x.groupby(level="PID")[c].diff()
        x[f"{c}_rolling_mean"]=x.groupby(level="PID")[c].transform(lambda s:s.rolling(3,min_periods=1).mean())
    x=x.replace([np.inf,-np.inf],np.nan).fillna(x.median(numeric_only=True))
    blocks=[]
    for prefix in ["process_","memory_","disk_"]:
        cols=[c for c in x.columns if c.startswith(prefix)]
        if cols: blocks.append(RobustScaler().fit_transform(x[cols]))
    avail=x[["has_process","has_memory","has_disk"]].to_numpy(); X=np.hstack(blocks+[avail])
    Z=PCA(n_components=0.95,random_state=SEED).fit_transform(X)
    cluster=MiniBatchKMeans(n_clusters=8,random_state=SEED,batch_size=2048,n_init=20).fit_predict(Z)
    assignments=pd.DataFrame({"PID":x.index.get_level_values("PID"),"window":x.index.get_level_values("window"),"cluster":cluster})
    gt=pd.concat([pd.read_csv(d/f"GroundTruth_Linux_{name}.csv",encoding="utf-8-sig") for name in ["process","memory","disk"]],ignore_index=True)
    gt["window"]=pd.to_datetime(gt["ts"],unit="s",utc=True).dt.floor(WINDOW)
    # Ground truth enters only after unsupervised discovery.
    gt=(gt.groupby(["PID","window"])["type"].agg(lambda s:s.value_counts().index[0]).reset_index())
    ev=assignments.merge(gt,on=["PID","window"],how="left"); ev["type"]=ev["type"].fillna("normal")
    comp=pd.crosstab(ev["cluster"],ev["type"]); comp.to_csv(out/"cluster_composition.csv")
    mapping=ev.groupby("cluster")["type"].agg(lambda s:s.value_counts().index[0]).to_dict(); ev["discovered_type"]=ev["cluster"].map(mapping)
    actual=(ev["type"]!="normal").astype(int); predicted=(ev["discovered_type"]!="normal").astype(int); codes=pd.factorize(ev["type"])[0]
    metrics={"window":WINDOW,"rows":len(ev),"nmi":normalized_mutual_info_score(codes,ev["cluster"]),"ari":adjusted_rand_score(codes,ev["cluster"]),
             "attack_recall":recall_score(actual,predicted,zero_division=0),"attack_f1":f1_score(actual,predicted,zero_division=0),
             "cluster_mapping":{str(k):v for k,v in mapping.items()}}
    ev.to_csv(out/"episode_discovery_assignments.csv",index=False); (out/"metrics.json").write_text(json.dumps(metrics,indent=2)); print(json.dumps(metrics,indent=2))

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--data-dir",default="data"); ap.add_argument("--output-dir",default="results/exp4"); a=ap.parse_args(); main(a.data_dir,a.output_dir)
