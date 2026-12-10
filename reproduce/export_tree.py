"""Export the tuned decision tree (gini, depth 8) for the project page.

The page runs this tree in the browser so a visitor can score a made up
transaction. It is trained exactly like the tree in rerun_models.py
(same balancing, features, scaling and split), then written to
docs/model/tree.js with the scaling and currency encodings it needs.

    python reproduce/export_tree.py PATH/LI-Medium_and_all_filtered.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aml_pipeline import LABEL, balance, build_features, standardise_and_split  # noqa: E402


def main(path: str) -> None:
    df = balance(pd.read_csv(path), 500_000)
    X, y = build_features(df)
    X_train, X_test, y_train, y_test = standardise_and_split(X, y)
    tree = DecisionTreeClassifier(criterion="gini", max_depth=8).fit(X_train, y_train)
    accuracy = accuracy_score(y_test, tree.predict(X_test))

    t = tree.tree_
    share = t.value[:, 0, :] / t.value[:, 0, :].sum(axis=1, keepdims=True)
    freq = {col: (df[col].value_counts() / len(df)).round(6).to_dict()
            for col in ["Payment Currency", "Receiving Currency"]}
    numeric = X.astype(float)
    out = {
        "note": "Decision tree (gini, max depth 8) trained by reproduce/export_tree.py on the "
                "notebook's balanced data. Inputs are standardised with the mean and std below.",
        "test_accuracy": round(float(accuracy), 4),
        "features": list(X.columns),
        "mean": numeric.mean().round(6).tolist(),
        "std": numeric.std(ddof=0).round(6).tolist(),
        "currency_frequency": freq,
        "left": t.children_left.tolist(),
        "right": t.children_right.tolist(),
        "feature": t.feature.tolist(),
        "threshold": [round(float(v), 6) for v in t.threshold],
        "p_laundering": [round(float(v), 4) for v in share[:, 1]],
        "samples": t.n_node_samples.tolist(),
        "importance": dict(sorted(((c, round(float(v), 4)) for c, v in zip(X.columns, tree.feature_importances_)),
                                  key=lambda kv: -kv[1])),
    }
    target = Path(__file__).resolve().parents[1] / "docs" / "model" / "tree.js"
    target.parent.mkdir(parents=True, exist_ok=True)
    # A script file (not JSON) so the page also works when opened from disk.
    target.write_text("window.AML_TREE = " + json.dumps(out, separators=(",", ":")) + ";\n")
    print(f"tree: {t.node_count} nodes, test accuracy {accuracy:.4f}, written to {target}")
    print("importance:", out["importance"])


if __name__ == "__main__":
    main(sys.argv[1])
