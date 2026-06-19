"""
XGBoost baseline — flattened per-transaction features.
Used as the benchmark to beat with sequence models.
"""
import xgboost as xgb
import shap
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score


class XGBFraudBaseline:
    def __init__(self, **kwargs):
        self.model = xgb.XGBClassifier(
            n_estimators=500,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=100,   # adjust for class imbalance
            eval_metric="aucpr",
            use_label_encoder=False,
            **kwargs
        )
        self.explainer = None

    def fit(self, X_train, y_train, X_val, y_val):
        self.model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            early_stopping_rounds=20,
            verbose=50
        )
        self.explainer = shap.TreeExplainer(self.model)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X)[:, 1]

    def evaluate(self, X, y):
        preds = self.predict_proba(X)
        return {
            "roc_auc": roc_auc_score(y, preds),
            "avg_precision": average_precision_score(y, preds)
        }

    def explain(self, X):
        return self.explainer.shap_values(X)
