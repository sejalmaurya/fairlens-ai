from pathlib import Path
import pandas as pd
import numpy as np

def load_data():
    return pd.read_csv(Path(__file__).parent / "data/sample.csv")

def audit(data, threshold=0.5):
    cols=["group","y_true","score"]
    if not set(cols).issubset(data.columns) or data.empty:
        raise ValueError("CSV must contain group, y_true, score and at least one row")
    x=data[cols].copy()
    if x.isna().any().any() or not x.y_true.isin([0,1]).all():
        raise ValueError("Groups, binary labels and scores cannot be missing")
    x.score=pd.to_numeric(x.score,errors="coerce")
    if not x.score.between(0,1).all() or not 0<=threshold<=1:
        raise ValueError("Scores and threshold must be between zero and one")
    x["pred"]=(x.score>=threshold).astype(int)
    rows=[]
    for name,g in x.groupby("group",sort=False):
        pos=g[g.y_true==1]; neg=g[g.y_true==0]
        rows.append({"group":str(name),"count":len(g),"accuracy":(g.pred==g.y_true).mean(),"positive_rate":g.pred.mean(),"tpr":pos.pred.mean(),"fpr":neg.pred.mean()})
    table=pd.DataFrame(rows).set_index("group")
    def gap(col):
        a=table[col]
        return float(a.max()-a.min()) if len(a)>1 and a.notna().all() else np.nan
    tpr,fpr=gap("tpr"),gap("fpr")
    return table,{"accuracy":float((x.pred==x.y_true).mean()),"demographic_parity_gap":gap("positive_rate"),"equalized_odds_gap":max(tpr,fpr) if np.isfinite([tpr,fpr]).all() else np.nan}
