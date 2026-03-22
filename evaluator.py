#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
evaluator.py - 个体评估器

核心改进：
  - 个体选择的电极真正决定使用哪些特征列
  - 特征组在每个电极内部选择，而不是对固定 96 维切片
"""
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import roc_auc_score

from postprocessor import PostProcessor, compute_comfort, compute_event_metrics
from seizure_config import CLASSIFICATION_THRESHOLD, STANDARD_ELECTRODES
from feature_extractor import PER_ELECTRODE_DIMS, PER_ELECTRODE_TOTAL

import warnings
warnings.filterwarnings("ignore")


ELECTRODE_TO_INDEX = {name: i for i, name in enumerate(STANDARD_ELECTRODES)}

GROUP_OFFSETS = {
    0: list(range(0, PER_ELECTRODE_DIMS["stat"])),
    1: list(range(PER_ELECTRODE_DIMS["stat"], PER_ELECTRODE_DIMS["stat"] + PER_ELECTRODE_DIMS["nsd"])),
    2: list(range(
        PER_ELECTRODE_DIMS["stat"] + PER_ELECTRODE_DIMS["nsd"],
        PER_ELECTRODE_DIMS["stat"] + PER_ELECTRODE_DIMS["nsd"] + PER_ELECTRODE_DIMS["spectral"],
    )),
    3: list(range(
        PER_ELECTRODE_DIMS["stat"] + PER_ELECTRODE_DIMS["nsd"] + PER_ELECTRODE_DIMS["spectral"],
        PER_ELECTRODE_TOTAL,
    )),
}
GROUP_OFFSETS[4] = GROUP_OFFSETS[0] + GROUP_OFFSETS[1]
GROUP_OFFSETS[5] = GROUP_OFFSETS[1] + GROUP_OFFSETS[2]
GROUP_OFFSETS[6] = GROUP_OFFSETS[2] + GROUP_OFFSETS[3]
GROUP_OFFSETS[7] = list(range(PER_ELECTRODE_TOTAL))


def _feature_cols_for_electrode(electrode, feature_group):
    elec_idx = ELECTRODE_TO_INDEX.get(electrode)
    if elec_idx is None:
        return []
    base = elec_idx * PER_ELECTRODE_TOTAL
    return [base + off for off in GROUP_OFFSETS.get(feature_group, GROUP_OFFSETS[7])]


def _select_features(X, decoded):
    dims = set()
    for hf in decoded["hyper_features"]:
        dims.update(_feature_cols_for_electrode(hf["electrode"], hf["feature_group"]))
    cols = sorted(dims)
    if not cols:
        return np.array([]) if X.ndim == 1 else np.empty((X.shape[0], 0))
    if X.ndim == 1:
        return X[cols]
    return X[:, cols]


def _pick_window(decoded):
    from collections import Counter
    lengths = [hf["window_length"] for hf in decoded["hyper_features"]]
    return Counter(lengths).most_common(1)[0][0]


class BaseEvaluator:
    def __init__(self, train_data, val_data):
        self.train_data = train_data
        self.val_data = val_data
        self.scaler = StandardScaler()

    def get_features(self, data_list, decoded):
        w_sec = _pick_window(decoded)
        Xs, ys = [], []
        for seizure in data_list:
            for w in [w_sec, 30, 20, 40, 10]:
                if w in seizure["features"]:
                    feats, labels = seizure["features"][w]
                    feats = _select_features(feats, decoded)
                    if feats.size == 0:
                        continue
                    Xs.append(feats)
                    ys.append(labels)
                    break
        if not Xs:
            return np.array([]), np.array([])
        return np.vstack(Xs), np.hstack(ys)

    def build_clf(self, y_train):
        weights = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
        cw = {int(c): w for c, w in zip(np.unique(y_train), weights)}
        return RandomForestClassifier(
            n_estimators=50,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight=cw,
            random_state=42,
            n_jobs=1,
        )

    def predict_records(self, clf, scaler, data_list, decoded, use_post=False):
        w_sec = _pick_window(decoded)
        prob_per_rec, pred_per_rec, labels_per_rec = [], [], []
        for seizure in data_list:
            for w in [w_sec, 30, 20, 40, 10]:
                if w in seizure["features"]:
                    feats, labels = seizure["features"][w]
                    feats = _select_features(feats, decoded)
                    if feats.size == 0:
                        continue
                    feats_s = scaler.transform(feats)
                    proba = clf.predict_proba(feats_s)[:, 1]
                    if use_post:
                        pred = self.postprocessor.process(proba)
                    else:
                        pred = (proba >= CLASSIFICATION_THRESHOLD).astype(int)
                    prob_per_rec.append(proba)
                    pred_per_rec.append(pred)
                    labels_per_rec.append(labels)
                    break
        return prob_per_rec, pred_per_rec, labels_per_rec

    def compute_metrics(self, pred, true, hyper_features):
        tp = np.sum((pred == 1) & (true == 1))
        tn = np.sum((pred == 0) & (true == 0))
        fp = np.sum((pred == 1) & (true == 0))
        fn = np.sum((pred == 0) & (true == 1))
        sensitivity = tp / (tp + fn + 1e-10)
        specificity = tn / (tn + fp + 1e-10)
        electrodes = [hf["electrode"] for hf in hyper_features]
        comfort = compute_comfort(electrodes)
        return sensitivity, specificity, comfort

    def compute_auc(self, train_data, test_data, decoded=None):
        if decoded is None:
            decoded = {
                "hyper_features": [
                    {"window_length": 30, "feature_group": 7, "electrode": "FP1", "window_delay": 0}
                ]
            }
        X_tr, y_tr = self.get_features(train_data, decoded)
        X_te, y_te = self.get_features(test_data, decoded)
        if len(X_tr) == 0 or len(X_te) == 0:
            return 0.5
        sc = StandardScaler()
        X_tr_s = sc.fit_transform(X_tr)
        X_te_s = sc.transform(X_te)
        clf = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            class_weight="balanced",
            random_state=42,
            n_jobs=1,
        )
        clf.fit(X_tr_s, y_tr)
        try:
            return roc_auc_score(y_te, clf.predict_proba(X_te_s)[:, 1])
        except Exception:
            return 0.5


class EvaluatorWithPost(BaseEvaluator):
    def __init__(self, train_data, val_data):
        super().__init__(train_data, val_data)
        self.postprocessor = PostProcessor(threshold=0.2, window_size=1)

    def evaluate(self, individual):
        decoded = individual.decode()
        X_tr, y_tr = self.get_features(self.train_data, decoded)
        X_val, y_val = self.get_features(self.val_data, decoded)

        if len(X_tr) == 0 or len(X_val) == 0:
            return (1.0, 1.0, 1.0)
        if np.sum(y_tr) < 5 or (len(y_tr) - np.sum(y_tr)) < 5:
            return (1.0, 1.0, 1.0)

        X_tr_s = self.scaler.fit_transform(X_tr)
        X_val_s = self.scaler.transform(X_val)
        clf = self.build_clf(y_tr)
        try:
            clf.fit(X_tr_s, y_tr)
        except Exception:
            return (1.0, 1.0, 1.0)

        _, pred_per_rec, labels_per_rec = self.predict_records(
            clf, self.scaler, self.val_data, decoded, use_post=True
        )
        if not pred_per_rec:
            return (1.0, 1.0, 1.0)

        pred = np.hstack(pred_per_rec)
        true = np.hstack(labels_per_rec)
        _, spec, comf = self.compute_metrics(pred, true, decoded["hyper_features"])
        event_sens, event_far, _ = compute_event_metrics(pred_per_rec, labels_per_rec)

        if event_sens < 0.05 and spec > 0.95:
            return (0.99, 0.05, 1 - comf)
        if event_far > 20 and spec < 0.1:
            return (0.05, 0.99, 1 - comf)

        far_obj = min(event_far / 5.0, 1.0)
        far_obj = min(1.0, far_obj + max(0.0, 0.7 - spec) * 0.5)
        return (1 - event_sens, far_obj, 1 - comf)


class EvaluatorNoPost(BaseEvaluator):
    def evaluate(self, individual):
        decoded = individual.decode()
        X_tr, y_tr = self.get_features(self.train_data, decoded)
        X_val, y_val = self.get_features(self.val_data, decoded)

        if len(X_tr) == 0 or len(X_val) == 0:
            return (1.0, 1.0, 1.0)
        if np.sum(y_tr) < 5 or (len(y_tr) - np.sum(y_tr)) < 5:
            return (1.0, 1.0, 1.0)

        X_tr_s = self.scaler.fit_transform(X_tr)
        X_val_s = self.scaler.transform(X_val)
        clf = self.build_clf(y_tr)
        try:
            clf.fit(X_tr_s, y_tr)
        except Exception:
            return (1.0, 1.0, 1.0)

        _, pred_per_rec, labels_per_rec = self.predict_records(
            clf, self.scaler, self.val_data, decoded, use_post=False
        )
        if not pred_per_rec:
            return (1.0, 1.0, 1.0)

        pred = np.hstack(pred_per_rec)
        true = np.hstack(labels_per_rec)
        _, spec, comf = self.compute_metrics(pred, true, decoded["hyper_features"])
        event_sens, event_far, _ = compute_event_metrics(pred_per_rec, labels_per_rec)
        far_obj = min(event_far / 5.0, 1.0)
        far_obj = min(1.0, far_obj + max(0.0, 0.7 - spec) * 0.5)
        return (1 - event_sens, far_obj, 1 - comf)
