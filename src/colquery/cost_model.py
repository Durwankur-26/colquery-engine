import os
import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .external_sort import generate_binary_dataset, external_merge_sort_hdf5


COST_FORMULA = "elapsed_sec ~ np.log1p(n_rows) * buffer_mb + np.log1p(cardinality) + skew"


def collect_cost_benchmarks(out_dir: str = "data/bench") -> pd.DataFrame:
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for n_rows in [30000, 60000, 120000]:
        for card in [5000, 50000]:
            for skew in [1.0, 1.4]:
                bin_p = os.path.join(out_dir, f"in_{n_rows}_{card}_{skew}.memmap")
                generate_binary_dataset(bin_p, n_rows=n_rows, cardinality=card, skew=skew)
                for buf_mb in [0.5, 2.0, 4.0]:
                    h5_p = os.path.join(out_dir, "tmp_out.h5")
                    res = external_merge_sort_hdf5(bin_p, n_rows, h5_p, buffer_mb=buf_mb, work_dir=os.path.join(out_dir, "runs"))
                    rows.append({
                        "n_rows": n_rows,
                        "cardinality": card,
                        "skew": skew,
                        "buffer_mb": buf_mb,
                        "n_runs": res["n_runs"],
                        "elapsed_sec": res["elapsed_sec"],
                    })
                if os.path.exists(bin_p):
                    os.remove(bin_p)

    df = pd.DataFrame(rows)
    df.to_parquet(os.path.join(out_dir, "cost_bench.parquet"), index=False)
    return df


def fit_cost_models(bench_df: pd.DataFrame) -> dict:
    y, X = patsy.dmatrices(COST_FORMULA, data=bench_df, return_type="dataframe")
    ols = sm.OLS(y, X).fit()

    feats = ["n_rows", "cardinality", "skew", "buffer_mb"]
    X_tr, X_te, y_tr, y_te = train_test_split(bench_df[feats], bench_df["elapsed_sec"], test_size=0.25, random_state=42)

    pipe = Pipeline([
        ("pre", ColumnTransformer([("num", StandardScaler(), feats)])),
        ("reg", HistGradientBoostingRegressor(max_depth=3, min_samples_leaf=5, random_state=42)),
    ])
    pipe.fit(X_tr, y_tr)
    preds = pipe.predict(X_te)

    return {
        "ols_r2": float(ols.rsquared),
        "ols_aic": float(ols.aic),
        "sk_r2": float(r2_score(y_te, preds)),
        "sk_mae": float(mean_absolute_error(y_te, preds)),
    }