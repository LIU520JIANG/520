#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run_exp3_rf_reallead_main.py

Unified main experiment with real bipolar leads.
- Uses real CHB-MIT bipolar leads for feature extraction and selection
- Patient-specific NSGA-II + RF + post-processing
- Reports event-level metrics as primary outputs
- Saves results to a fixed new directory without overwriting old experiment folders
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
from interpretability import (
    run_interpretability,
    plot_all_patients_topomap,
    plot_all_patients_summary_table,
)
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import roc_auc_score


OUTPUT_DIR = os.path.join(BASE_DIR, "results", "exp3_rf_reallead_main")
CACHE_DIR = os.path.join(BASE_DIR, "cache")
FIG_DIR = os.path.join(OUTPUT_DIR, "figures")
INTERP_DIR = os.path.join(OUTPUT_DIR, "interpretability")
for d in [OUTPUT_DIR, FIG_DIR, INTERP_DIR]:
    os.makedirs(d, exist_ok=True)

RUN_PIDS = ["chb01", "chb03", "chb04", "chb05", "chb06"]
PRIMARY_METRICS = ["specificity", "comfort", "auc", "event_sensitivity", "event_far", "event_lead"]


def build_rf(y_train, n_estimators=100):
    weights = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
    cw = {int(c): w for c, w in zip(np.unique(y_train), weights)}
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


def predict_records(clf, scaler, decoded, records, clf_threshold, fp_threshold, fp_window):
    post = PostProcessor(threshold=fp_threshold, window_size=fp_window)
    pred_per_rec = []
    labels_per_rec = []
    prob_per_rec = []
    w_sec = _pick_window(decoded)
    for rec in records:
        for w in [w_sec, 30, 20, 40, 10]:
            if w in rec["features"]:
                X_rec, y_rec = rec["features"][w]
                X_sel = _select_features(X_rec, decoded)
                X_rec_s = scaler.transform(X_sel)
                p_rec = clf.predict_proba(X_rec_s)[:, 1]
                pred_rec = post.process((p_rec >= clf_threshold).astype(float))
                prob_per_rec.append(p_rec)
                pred_per_rec.append(pred_rec)
                labels_per_rec.append(y_rec)
                break
    return prob_per_rec, pred_per_rec, labels_per_rec


def calibrate_thresholds(calib_data, decoded):
    min_spec = 0.70
    max_event_far = 3.0
    min_event_sens = 0.50
    candidates = []
    for thr in np.arange(0.35, 0.91, 0.05):
        for fp_thr in [0.40, 0.50, 0.60, 0.70, 0.80]:
            for fp_win in [1, 2, 3, 5, 7]:
                fold_specs = []
                fold_event_sens = []
                fold_event_far = []
                fold_event_lead = []

                for holdout_idx in range(len(calib_data)):
                    fold_train = [rec for i, rec in enumerate(calib_data) if i != holdout_idx]
                    fold_val = [calib_data[holdout_idx]]
                    if not fold_train or not fold_val:
                        continue

                    ev_fold = BaseEvaluator(fold_train, fold_val)
                    X_tr, y_tr = ev_fold.get_features(fold_train, decoded)
                    X_val, y_val = ev_fold.get_features(fold_val, decoded)
                    if len(X_tr) == 0 or len(X_val) == 0:
                        continue
                    if np.sum(y_tr) < 5 or (len(y_tr) - np.sum(y_tr)) < 5:
                        continue

                    sc_fold = StandardScaler()
                    X_tr_s = sc_fold.fit_transform(X_tr)
                    clf_fold = build_rf(y_tr)
                    clf_fold.fit(X_tr_s, y_tr)

                    _, pred_per_rec, labels_per_rec = predict_records(
                        clf_fold, sc_fold, decoded, fold_val, float(thr), float(fp_thr), int(fp_win)
                    )
                    if not pred_per_rec:
                        continue
                    pred = np.hstack(pred_per_rec)
                    true = np.hstack(labels_per_rec)
                    _, spec = sample_metrics(pred, true)
                    event_sens, event_far, event_lead = compute_event_metrics(pred_per_rec, labels_per_rec)
                    fold_specs.append(float(spec))
                    fold_event_sens.append(float(event_sens))
                    fold_event_far.append(float(event_far))
                    fold_event_lead.append(float(event_lead))

                if not fold_specs:
                    continue
                candidates.append({
                    "clf_threshold": float(thr),
                    "fp_threshold": float(fp_thr),
                    "fp_window": int(fp_win),
                    "specificity": float(np.mean(fold_specs)),
                    "event_sensitivity": float(np.mean(fold_event_sens)),
                    "event_far": float(np.mean(fold_event_far)),
                    "event_lead": float(np.mean(fold_event_lead)),
                    "n_folds": int(len(fold_specs)),
                })

    if not candidates:
        return {
            "clf_threshold": 0.5,
            "fp_threshold": 0.6,
            "fp_window": 5,
            "specificity": 0.0,
            "event_sensitivity": 0.0,
            "event_far": float("inf"),
            "event_lead": 0.0,
            "n_folds": 0,
        }

    feasible = [
        c for c in candidates
        if c["specificity"] >= min_spec
        and c["event_far"] <= max_event_far
        and c["event_sensitivity"] >= min_event_sens
    ]
    if feasible:
        return min(feasible, key=lambda c: (c["event_far"], -c["event_sensitivity"], -c["specificity"]))

    return min(
        candidates,
        key=lambda c: (
            max(0.0, c["event_far"] - max_event_far),
            max(0.0, min_spec - c["specificity"]),
            max(0.0, min_event_sens - c["event_sensitivity"]),
            c["event_far"],
            -c["specificity"],
        ),
    )


def run_patient(pid):
    result = process_patient(pid, CACHE_DIR)
    if result is None:
        return None
    train_data, val_data, test_data, _ = result
    print(f"  Train:{len(train_data)} Val:{len(val_data)} Test:{len(test_data)}")

    evaluator = EvaluatorWithPost(train_data, val_data)
    optimizer = NSGA2Optimizer(pop_size=20, n_generations=10)
    pareto, history = optimizer.evolve(evaluator.evaluate)

    valid = [ind for ind in pareto if not (ind.fitness[0] >= 0.99 and ind.fitness[1] >= 0.99)]
    if not valid:
        return None
    best = max(valid, key=lambda ind: (1 - ind.fitness[0]) * 0.5 + (1 - ind.fitness[1]) * 0.35 + (1 - ind.fitness[2]) * 0.15)
    decoded = best.decode()

    calib_data = train_data + val_data
    ev_cal = BaseEvaluator(calib_data, test_data)
    X_tr_cal, y_tr_cal = ev_cal.get_features(calib_data, decoded)
    if len(X_tr_cal) == 0 or len(calib_data) < 2:
        return None

    chosen = calibrate_thresholds(calib_data, decoded)

    best_thr = chosen["clf_threshold"]
    best_fp_thr = chosen["fp_threshold"]
    best_fp_win = chosen["fp_window"]

    ev = BaseEvaluator(train_data + val_data, test_data)
    X_tr, y_tr = ev.get_features(train_data + val_data, decoded)
    X_te, y_te = ev.get_features(test_data, decoded)
    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr)
    X_te_s = sc.transform(X_te)
    clf = build_rf(y_tr)
    clf.fit(X_tr_s, y_tr)
    proba = clf.predict_proba(X_te_s)[:, 1]

    pred = PostProcessor(threshold=best_fp_thr, window_size=best_fp_win).process((proba >= best_thr).astype(float))
    _, spec = sample_metrics(pred, y_te)
    comfort = compute_comfort([hf["electrode"] for hf in decoded["hyper_features"]])
    try:
        auc = roc_auc_score(y_te, proba)
    except Exception:
        auc = 0.5

    _, pred_per_rec, labels_per_rec = predict_records(
        clf, sc, decoded, test_data, best_thr, best_fp_thr, best_fp_win
    )
    event_sens, event_far, event_lead = compute_event_metrics(pred_per_rec, labels_per_rec)

    test_results = {
        "specificity": spec,
        "comfort": comfort,
        "auc": float(auc),
        "event_sensitivity": float(event_sens),
        "event_far": float(event_far),
        "event_lead": float(event_lead),
    }
    print(
        f"  Spec:{spec:.4f} Comfort:{comfort:.4f} "
        f"AUC:{auc:.4f} EventSens:{event_sens:.4f} FAR:{event_far:.2f}/h Lead:{event_lead:.1f}min"
    )

    run_interpretability(pid, best, test_results, train_data + val_data, test_data, INTERP_DIR)
    return {
        "patient_id": pid,
        "history": history,
        "decoded": decoded,
        "params": {
            "clf_threshold": float(best_thr),
            "fp_threshold": float(best_fp_thr),
            "fp_window": int(best_fp_win),
        },
        "validation_choice": chosen,
        "test_results": test_results,
    }


def main():
    print("=" * 60)
    print("Exp3 RF Real-Lead Main")
    print("=" * 60)
    results = []
    for i, pid in enumerate(RUN_PIDS):
        print(f"\n[{i + 1}/{len(RUN_PIDS)}] {pid}")
        t0 = time.time()
        r = run_patient(pid)
        if r:
            results.append(r)
        print(f"  ({time.time() - t0:.1f}s)")

    if not results:
        print("No valid results.")
        return

    save_all(results, FIG_DIR, title_evo="Exp3 RF Real-Lead Evolution", title_cmp="Exp3 RF Real-Lead Results")
    plot_all_patients_topomap(results, INTERP_DIR)
    plot_all_patients_summary_table(results, INTERP_DIR)

    mean_results = {
        metric: float(np.mean([r["test_results"][metric] for r in results]))
        for metric in PRIMARY_METRICS
    }

    with open(os.path.join(OUTPUT_DIR, "results.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "timestamp": datetime.now().isoformat(),
                "experiment": "exp3_rf_reallead_main",
                "patients": RUN_PIDS,
                "results": [
                    {
                        "patient_id": r["patient_id"],
                        "params": r["params"],
                        "validation_choice": r["validation_choice"],
                        "decoded_summary": r["decoded"],
                        "test_results": r["test_results"],
                    }
                    for r in results
                ],
                "mean_results": mean_results,
            },
            f,
            indent=2,
        )

    print("\nMean results:")
    for metric in PRIMARY_METRICS:
        print(f"  {metric}: {mean_results[metric]:.4f}")
    print(f"\n[OK] Results saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
