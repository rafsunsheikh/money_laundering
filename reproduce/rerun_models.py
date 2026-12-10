"""Rerun the notebook's models on one machine and save the real scores.

Usage:
    python reproduce/rerun_models.py extracted PATH/LI-Medium_and_all_filtered.csv
    python reproduce/rerun_models.py same-file PATH/HI-Small_Trans.csv
    python reproduce/rerun_models.py extracted PATH/file.csv catboost mlp   (only these models)

"extracted" uses the notebook's own input file and keeps 500,000 non
laundering rows, as the notebook does. "same-file" uses one IBM file, so
laundering and normal rows come from the same simulated bank world; it
keeps the notebook's ratio of 500,000 normal rows to 386,163 laundering
rows.

Each model is trained once on the training split and scored on the test
split. The notebook's 10 fold cross validation is not repeated here.
"""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import pandas as pd
import sklearn
import xgboost
import catboost
from catboost import CatBoostClassifier
from sklearn.ensemble import AdaBoostClassifier, ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aml_pipeline import LABEL, balance, build_features, standardise_and_split  # noqa: E402

NOTEBOOK_RATIO = 500_000 / 386_163


def models():
    """The notebook's models with the notebook's settings."""
    return {
        "Logistic regression (default)": LogisticRegression(),
        "Logistic regression (tuned, C=0.001, l2)": LogisticRegression(C=0.001),  # l2 is the default penalty
        "Decision tree (default)": DecisionTreeClassifier(),
        "Decision tree (tuned, gini, depth 8)": DecisionTreeClassifier(criterion="gini", max_depth=8),
        "XGBoost (RobustScaler pipeline)": Pipeline([("s", RobustScaler()), ("c", XGBClassifier())]),
        "Random forest (RobustScaler pipeline)": Pipeline([("s", RobustScaler()), ("c", RandomForestClassifier(n_jobs=-1))]),
        "Extra trees (RobustScaler pipeline)": Pipeline([("s", RobustScaler()), ("c", ExtraTreesClassifier(n_jobs=-1))]),
        "AdaBoost (random forest base, 200)": AdaBoostClassifier(
            n_estimators=200, estimator=RandomForestClassifier(max_depth=2, random_state=0, n_jobs=-1), random_state=43),
        "CatBoost (1,000 iterations)": CatBoostClassifier(iterations=1000, learning_rate=0.1, verbose=0),
        "XGBoost (2,000 trees)": XGBClassifier(n_estimators=2000),
        "MLP (scikit-learn)": MLPClassifier(solver="sgd", hidden_layer_sizes=(32, 64, 32, 16, 8, 4), random_state=2),
    }


def score(model, X_test, y_test) -> dict:
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    return {
        "accuracy": round(accuracy_score(y_test, pred), 4),
        "precision": round(precision_score(y_test, pred), 4),
        "recall": round(recall_score(y_test, pred), 4),
        "f1": round(f1_score(y_test, pred), 4),
        "roc_auc": round(roc_auc_score(y_test, proba), 4),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def main(mode: str, path: str, only: list[str] | None = None) -> None:
    raw = pd.read_csv(path)
    positives = int((raw[LABEL] == 1).sum())
    n_negative = 500_000 if mode == "extracted" else round(positives * NOTEBOOK_RATIO)
    df = balance(raw, n_negative)
    del raw
    X, y = build_features(df)
    X_train, X_test, y_train, y_test = standardise_and_split(X, y)

    out = {
        "mode": mode,
        "input": Path(path).name,
        "rows": int(len(df)),
        "laundering_rows": int(y.sum()),
        "features": list(X.columns),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "xgboost": xgboost.__version__, "catboost": catboost.__version__,
                     "pandas": pd.__version__},
        "machine": f"{platform.system()} {platform.machine()}",
        "run_date": time.strftime("%Y-%m-%d"),
        "models": {},
    }
    print(f"{mode}: {out['rows']} rows, {out['laundering_rows']} laundering, "
          f"train {out['train_rows']}, test {out['test_rows']}", flush=True)
    for name, model in models().items():
        if only and not any(o.lower() in name.lower() for o in only):
            continue
        start = time.time()
        model.fit(X_train, y_train)
        result = score(model, X_test, y_test)
        result["train_seconds"] = round(time.time() - start, 1)
        out["models"][name] = result
        print(f"  {name}: {result}", flush=True)
        save(out)


def save(out: dict) -> None:
    """Write results after every model, keeping models saved by earlier runs."""
    results_dir = Path(__file__).resolve().parent / "results"
    results_dir.mkdir(exist_ok=True)
    path = results_dir / f"{out['mode']}.json"
    if path.exists():
        earlier = json.loads(path.read_text())["models"]
        out = {**out, "models": {**earlier, **out["models"]}}
    path.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:] or None)
