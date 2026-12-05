"""
Otel Rezervasyon İptal Tahmini – ortak model değerlendirme modülü (G3, G4).

Bütün modeller aynı koşullarda değerlendirilir:
  - aynı 5 katlı tabakalı çapraz doğrulama bölmeleri (StratifiedKFold, shuffle, random_state=42)
  - aynı ön işleme pipeline'ı (preprocessing.build_preprocessor), her katta yalnızca o katın eğitim kısmına fit edilir
  - aynı metrikler, hem eğitim hem doğrulama katında (aşırı öğrenme kontrolü için)
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

import preprocessing as pp

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=pp.RANDOM_STATE)

METRICS = ["accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "pr_auc"]
METRIC_TR = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
             "specificity": "Specificity", "f1": "F1-Score", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC"}


def make_pipeline(estimator, scale: bool = True) -> Pipeline:
    return Pipeline([("onisleme", pp.build_preprocessor(scale=scale)), ("model", estimator)])


def scores_of(model, X):
    """Pozitif sınıf (iptal) için sürekli skor: olasılık varsa olasılık, yoksa karar fonksiyonu."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def compute_metrics(y_true, y_pred, y_score) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred),
        "specificity": recall_score(y_true, y_pred, pos_label=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_score),
        "pr_auc": average_precision_score(y_true, y_score),
    }


def evaluate_cv(pipeline, X, y, cv=CV, train_scores: bool = True):
    """Her katta modeli eğitir, eğitim ve doğrulama metriklerini, süreleri ve kat dışı (OOF) skorları döndürür."""
    X = X.reset_index(drop=True); y = pd.Series(y).reset_index(drop=True)
    rows = []
    oof_score = np.zeros(len(y)); oof_pred = np.zeros(len(y), dtype=int)
    for k, (tr, va) in enumerate(cv.split(X, y), 1):
        m = clone(pipeline)
        t0 = time.perf_counter(); m.fit(X.iloc[tr], y.iloc[tr]); fit_t = time.perf_counter() - t0
        t0 = time.perf_counter(); s_va = scores_of(m, X.iloc[va]); p_va = m.predict(X.iloc[va])
        pred_t = time.perf_counter() - t0
        oof_score[va], oof_pred[va] = s_va, p_va
        row = {"kat": k, "fit_süresi_sn": fit_t, "tahmin_süresi_sn": pred_t}
        row.update({f"val_{n}": v for n, v in compute_metrics(y.iloc[va], p_va, s_va).items()})
        if train_scores:
            s_tr = scores_of(m, X.iloc[tr]); p_tr = m.predict(X.iloc[tr])
            row.update({f"train_{n}": v for n, v in compute_metrics(y.iloc[tr], p_tr, s_tr).items()})
        rows.append(row)
    return {"folds": pd.DataFrame(rows), "oof_score": oof_score, "oof_pred": oof_pred, "y": y.values}


def summarize(results: dict, prefix: str = "val") -> pd.DataFrame:
    """{model_adı: evaluate_cv çıktısı} → model başına ortalama (± std) tablo."""
    out = []
    for name, r in results.items():
        f = r["folds"]
        row = {"model": name}
        for m in METRICS:
            row[METRIC_TR[m]] = f[f"{prefix}_{m}"].mean()
            row[METRIC_TR[m] + " std"] = f[f"{prefix}_{m}"].std()
        row["Eğitim süresi (sn/kat)"] = f["fit_süresi_sn"].mean()
        out.append(row)
    return pd.DataFrame(out).set_index("model")


def oof_confusion(r) -> np.ndarray:
    return confusion_matrix(r["y"], r["oof_pred"])
