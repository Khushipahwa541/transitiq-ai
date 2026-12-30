"""Chronological training, calibration and held-out evaluation."""
import argparse, json, math, time
from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_pinball_loss
from .data import generate
from .network import FEATURES

def metrics(y, median, upper):
    return {"mae_min":float(mean_absolute_error(y,median)),
            "rmse_min":float(np.sqrt(mean_squared_error(y,median))),
            "p90_pinball":float(mean_pinball_loss(y,upper,alpha=.9)),
            "upper_coverage":float(np.mean(y<=upper)),
            "mean_upper_min":float(np.mean(upper)),
            "mean_upper_width_min":float(np.mean(upper-median))}

def train(output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    df=generate()
    train_df=df[df.day<168];cal=df[(df.day>=168)&(df.day<204)];test=df[df.day>=204]
    x=train_df[FEATURES];y=train_df.delay
    models={}
    start=time.perf_counter()
    for name,q in [("median",.5),("upper",.9)]:
        models[name]=HistGradientBoostingRegressor(loss="quantile",quantile=q,max_iter=140,
              learning_rate=.07,max_leaf_nodes=25,min_samples_leaf=40,random_state=42).fit(x,y)
    raw_cal=np.maximum(models["median"].predict(cal[FEATURES]),models["upper"].predict(cal[FEATURES]))
    residual=np.sort(cal.delay.to_numpy()-raw_cal)
    rank=min(len(residual),math.ceil((len(residual)+1)*.90))
    correction=max(0.,float(residual[rank-1]))
    median=np.maximum(0.,models["median"].predict(test[FEATURES]))
    raw_upper=np.maximum(median,models["upper"].predict(test[FEATURES]))
    upper=raw_upper+correction
    # Baseline: historical corridor x peak bucket medians and empirical upper bounds.
    def bucket(frame):
        return np.where(frame.hour.isin([7,8,9,16,17,18,19]) & (frame.weekday<5),"peak","off")
    base=train_df.assign(bucket=bucket(train_df)).groupby(["edge_id","bucket"]).delay
    b50=base.quantile(.5).to_dict();b90=base.quantile(.9).to_dict()
    keys=list(zip(test.edge_id,bucket(test)))
    bm=np.array([b50.get(k,y.median()) for k in keys]);bu=np.array([b90.get(k,y.quantile(.9)) for k in keys])
    report={"data":"synthetic, seeded 42; fictional city","rows":len(df),
            "train_rows":len(train_df),"calibration_rows":len(cal),"test_rows":len(test),
            "split_days":{"train":[0,167],"calibration":[168,203],"test":[204,239]},
            "baseline":metrics(test.delay,bm,bu),
            "ml_uncalibrated":metrics(test.delay,median,raw_upper),
            "ml_calibrated":metrics(test.delay,median,upper),
            "calibration_offset_min":correction,
            "train_seconds":round(time.perf_counter()-start,2),
            "features":FEATURES,"seed":42,
            "caveat":"Synthetic, temporally shifted data. Marginal segment test coverage is measured; no guarantee for future drift or whole routes."}
    joblib.dump({"models":models,"offset":correction,"features":FEATURES},output/"model.joblib",compress=3)
    (output/"metrics.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",default="artifacts");a=p.parse_args();train(a.output)
