from __future__ import annotations

from typing import Dict, Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import accuracy_score, f1_score, classification_report
import joblib

from . import config, data_prep, thresholds


def train_threshold_model(random_state: int = 42) -> Dict[str, Any]:
    df = data_prep.load_processed()
    df = df.copy()

    if config.COL_IRREVERSIBLE_LABEL not in df.columns:
        df = thresholds.add_pseudo_irreversible_label(df)

    X = thresholds.get_supervised_features(df)
    y = df[config.COL_IRREVERSIBLE_LABEL].astype(int)

    if y.nunique() < 2:
        raise ValueError("Not enough class variation to train a threshold model.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=random_state, stratify=y
    )

    clf = DecisionTreeClassifier(max_depth=3, random_state=random_state)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)

    acc = float(accuracy_score(y_test, y_pred))
    f1 = float(f1_score(y_test, y_pred))

    report = classification_report(y_test, y_pred, output_dict=False)

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, config.TREE_MODEL_PATH)

    tree_rules = export_text(clf, feature_names=list(X.columns))

    return {
        "accuracy": acc,
        "f1": f1,
        "report": report,
        "tree_rules": tree_rules,
        "model_path": str(config.TREE_MODEL_PATH),
    }
