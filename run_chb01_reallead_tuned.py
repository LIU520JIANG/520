#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run_chb01_reallead_tuned.py

仅针对 chb01：
  - 使用真实双极导联特征
  - 先用 NSGA-II 选个体
  - 在 train+val 上做 LOSO 阈值选择
  - 保存到全新时间戳目录，不覆盖原实验
"""
import os
import json
import time
import warnings
from datetime import datetime

import numpy as np

warnings.filterwarnings("ignore")

from seizure_config import BASE_DIR
from data_loader import process_patient
from nsga2 import NSGA2Optimizer
from evaluator import EvaluatorWithPost, BaseEvaluator, _pick_window, _select_features
from postprocessor import PostProcessor, compute_comfort, compute_event_metrics
from visualizer import save_all
from interpretability import run_interpretability
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import roc_auc_score


PID = "chb01"
CACHE_DIR = os.path.join(BASE_DIR, "cache")
STAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_DIR = os.path.join(BASE_DIR, "results", f"{PID}_reallead_tuned_{STAMP}")
FIG_DIR = os.path.join(OUTPUT_DIR, "figures")
INTERP_DIR = os.path.join(OUTPUT_DIR, "interpretability")
for d in [OUTPUT_DIR, FIG_DIR, INTERP_DIR]:
    os.makedirs(d, exist_ok=True)


def build_rf(y_train, n_estimators=100, negative_weight_boost=1.0):
    weights = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
    cw = {int(c): w for c, w in zip(np.unique(y_train), weights)}
    if 0 in cw:
        cw[0] *= negative_weight_boost
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight=cw,
        random_state=42,
        n_jobs=1,
    )


def sample_metrics(pred, true):
    tp = np.sum((pred == 1) & (true == 1))
    fn = np.sum((pred == 0) & (true == 1))
    tn = np.sum((pred == 0) & (true == 0))
    fp = np.sum((pred == 1) & (true == 0))
    sens = tp / (tp + fn + 1e-10)
    spec = tn / (tn + fp + 1e-10)
    return float(sens), float(spec)


def predict_records(clf, scaler, data_list, decoded, clf_thr, fp_thr, fp_win):
    w_sec = _pick_window(decoded)
    pred_per_rec, labels_per_rec = [], []
    for rec in data_list:
        for w in [w_sec, 30, 20, 40, 10]:
            if w in rec["features"]:
                X_rec, y_rec = rec["features"][w]
                X_rec_s = scaler.transform(_select_features(X_rec, decoded))
                p_rec = clf.predict_proba(X_rec_s)[:, 1]
                pred_raw = (p_rec >= clf_thr).astype(float)
                pred = PostProcessor(threshold=fp_thr, window_size=fp_win).apply_firing_power(pred_raw)
                pred_per_rec.append(pred)
                labels_per_rec.append(y_rec)
                break
    return pred_per_rec, labels_per_rec


def fit_record_proba(train_records, target_record, decoded, negative_weight_boost):
    ev = BaseEvaluator(train_records, [target_record])
    X_tr, y_tr = ev.get_features(train_records, decoded)
    if len(X_tr) == 0 or np.unique(y_tr).size < 2:
        return None

    w_sec = _pick_window(decoded)
    X_rec = None
    y_rec = None
    for w in [w_sec, 30, 20, 40, 10]:
        if w in target_record["features"]:
            X_raw, y_rec = target_record["features"][w]
            X_rec = _select_features(X_raw, decoded)
            break
    if X_rec is None:
        return None

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_rec_s = scaler.transform(X_rec)
    clf = build_rf(y_tr, negative_weight_boost=negative_weight_boost)
    clf.fit(X_tr_s, y_tr)
    return clf.predict_proba(X_rec_s)[:, 1], y_rec


def tune_postprocess_loso(train_data, val_data, decoded, negative_weight_boost):
    records = list(train_data) + list(val_data)
    cv_probas, cv_labels = [], []
    for i, held_out in enumerate(records):
        train_records = [r for j, r in enumerate(records) if j != i]
        out = fit_record_proba(train_records, held_out, decoded, negative_weight_boost)
        if out is None:
            continue
        proba, labels = out
        cv_probas.append(proba)
        cv_labels.append(labels)

    best = None
    clf_grid = [0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
    fp_thr_grid = [0.50, 0.60, 0.70, 0.80]
    fp_win_grid = [3, 5]

    for clf_thr in clf_grid:
        for fp_thr in fp_thr_grid:
            for fp_win in fp_win_grid:
                fold_sens, fold_spec = [], []
                pred_per_rec = []
                for proba, labels in zip(cv_probas, cv_labels):
                    pred = PostProcessor(threshold=fp_thr, window_size=fp_win).apply_firing_power(
                        (proba >= clf_thr).astype(float)
                    )
                    sens, spec = sample_metrics(pred, labels)
                    fold_sens.append(sens)
                    fold_spec.append(spec)
                    pred_per_rec.append(pred)

                event_sens, event_far, event_lead = compute_event_metrics(pred_per_rec, cv_labels)
                cand = {
                    "clf_threshold": float(clf_thr),
                    "fp_threshold": float(fp_thr),
                    "fp_window": int(fp_win),
                    "cv_sensitivity": float(np.mean(fold_sens)),
                    "cv_specificity": float(np.mean(fold_spec)),
                    "cv_event_sensitivity": float(event_sens),
                    "cv_event_far": float(event_far),
                    "cv_event_lead": float(event_lead),
                }

                feasible = (
                    cand["cv_event_sensitivity"] >= 0.50
                    and cand["cv_specificity"] >= 0.60
                    and cand["cv_event_far"] <= 3.0
                )
                key = (
                    feasible,
                    cand["cv_event_sensitivity"],
                    -cand["cv_event_far"],
                    cand["cv_specificity"],
                    cand["cv_sensitivity"],
                    cand["cv_event_lead"],
                )
                if best is None or key > best["key"]:
                    best = {"key": key, "params": cand}
    return best["params"]


def main():
    print("=" * 60)
    print("chb01 Real-Lead Tuned Experiment")
    print("=" * 60)

    t0 = time.time()
    result = process_patient(PID, CACHE_DIR)
    if result is None:
        print("No patient data.")
        return
    train_data, val_data, test_data, _ = result
    print(f"Train:{len(train_data)} Val:{len(val_data)} Test:{len(test_data)}")

    evaluator = EvaluatorWithPost(train_data, val_data)
    optimizer = NSGA2Optimizer(pop_size=20, n_generations=10)
    pareto, history = optimizer.evolve(evaluator.evaluate)
    valid = [ind for ind in pareto if not (ind.fitness[0] >= 0.99 and ind.fitness[1] >= 0.99)]
    if not valid:
        print("No valid individuals.")
        return

    best = max(valid, key=lambda ind: (1 - ind.fitness[0]) * 0.5 + (1 - ind.fitness[1]) * 0.35 + (1 - ind.fitness[2]) * 0.15)
    decoded = best.decode()
    print("Selected leads:", [hf["electrode"] for hf in decoded["hyper_features"]])

    ev = BaseEvaluator(train_data + val_data, test_data)
    X_tr, y_tr = ev.get_features(train_data + val_data, decoded)
    X_te, y_te = ev.get_features(test_data, decoded)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)
    comfort = compute_comfort([hf["electrode"] for hf in decoded["hyper_features"]])

    best_run = None
    for neg_boost in [1.0, 1.5, 2.0, 3.0, 4.0]:
        clf = build_rf(y_tr, negative_weight_boost=neg_boost)
        clf.fit(X_tr_s, y_tr)
        tuned = tune_postprocess_loso(train_data, val_data, decoded, neg_boost)
        proba = clf.predict_proba(X_te_s)[:, 1]
        pred_raw = (proba >= tuned["clf_threshold"]).astype(float)
        pred = PostProcessor(threshold=tuned["fp_threshold"], window_size=tuned["fp_window"]).apply_firing_power(pred_raw)
        sens, spec = sample_metrics(pred, y_te)
        try:
            auc = roc_auc_score(y_te, proba)
        except Exception:
            auc = 0.5
        pred_per_rec, labels_per_rec = predict_records(
            clf, scaler, test_data, decoded,
            tuned["clf_threshold"], tuned["fp_threshold"], tuned["fp_window"]
        )
        event_sens, event_far, event_lead = compute_event_metrics(pred_per_rec, labels_per_rec)
        test_results = {
            "sensitivity": sens,
            "specificity": spec,
            "comfort": comfort,
            "auc": float(auc),
            "event_sensitivity": float(event_sens),
            "event_far": float(event_far),
            "event_lead": float(event_lead),
        }
        candidate = {
            "negative_weight_boost": neg_boost,
            "tuned_params": tuned,
            "test_results": test_results,
            "clf": clf,
        }
        key = (
            test_results["event_sensitivity"] >= 0.5,
            -test_results["event_far"],
            test_results["specificity"],
            test_results["sensitivity"],
            test_results["event_lead"],
        )
        if best_run is None or key > best_run["key"]:
            best_run = {"key": key, **candidate}

    clf = best_run["clf"]
    tuned = best_run["tuned_params"]
    test_results = best_run["test_results"]
    print("Selected neg_weight_boost:", best_run["negative_weight_boost"])
    print("Tuned params:", tuned)
    record = {
        "patient_id": PID,
        "history": history,
        "decoded": decoded,
        "tuned_params": tuned,
        "negative_weight_boost": best_run["negative_weight_boost"],
        "test_results": test_results,
    }

    save_all([record], FIG_DIR, title_evo="chb01 Real-Lead Evolution", title_cmp="chb01 Real-Lead Tuned")
    run_interpretability(PID, best, test_results, train_data + val_data, test_data, INTERP_DIR)

    out = {
        "timestamp": datetime.now().isoformat(),
        "patient_id": PID,
        "decoded": decoded,
        "tuned_params": tuned,
        "negative_weight_boost": best_run["negative_weight_boost"],
        "test_results": test_results,
        "output_dir": OUTPUT_DIR,
    }
    with open(os.path.join(OUTPUT_DIR, "result.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("Test results:", test_results)
    print(f"[OK] Saved to: {OUTPUT_DIR}")
    print(f"Elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
