#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run_exp3_rf_reallead_main_no_post.py

No-postprocessing ablation built on the current real-lead main pipeline.

Keeps the main experiment consistent in:
- patient split
- NSGA-II search objective and best-individual selection
- RF training configuration
- validation calibration logic

Only difference:
- final test evaluation removes PostProcessor and uses raw thresholded outputs

Outputs:
- results/exp3_rf_reallead_main_no_post/results.json
- results/exp3_rf_reallead_main_no_post/figures/*.png
- results/exp3_rf_reallead_main_no_post/interpretability/*
"""
import json
import os
import time
import warnings
from datetime import datetime

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

warnings.filterwarnings("ignore")

from data_loader import process_patient
from evaluator import BaseEvaluator, EvaluatorWithPost, _pick_window, _select_features
from interpretability import (
    plot_all_patients_summary_table,
    plot_all_patients_topomap,
    run_interpretability,
)
from nsga2 import NSGA2Optimizer
from postprocessor import PostProcessor, compute_comfort, compute_event_metrics
from seizure_config import BASE_DIR
from visualizer import save_all


OUTPUT_DIR = os.path.join(BASE_DIR, "results", "exp3_rf_reallead_main_no_post")
MAIN_RESULTS_PATH = os.path.join(BASE_DIR, "results", "exp3_rf_reallead_main", "results.json")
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


def predict_records_with_optional_post(clf, scaler, decoded, records, clf_threshold, fp_threshold=None, fp_window=None):
    post = None
    if fp_threshold is not None and fp_window is not None:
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
                if X_sel.size == 0:
                    continue
                X_rec_s = scaler.transform(X_sel)
                p_rec = clf.predict_proba(X_rec_s)[:, 1]
                raw_pred = (p_rec >= clf_threshold).astype(int)
                pred_rec = post.process(raw_pred) if post is not None else raw_pred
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

                    _, pred_per_rec, labels_per_rec = predict_records_with_optional_post(
                        clf_fold,
                        sc_fold,
                        decoded,
                        fold_val,
                        float(thr),
                        float(fp_thr),
                        int(fp_win),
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

                candidates.append(
                    {
                        "clf_threshold": float(thr),
                        "fp_threshold": float(fp_thr),
                        "fp_window": int(fp_win),
                        "specificity": float(np.mean(fold_specs)),
                        "event_sensitivity": float(np.mean(fold_event_sens)),
                        "event_far": float(np.mean(fold_event_far)),
                        "event_lead": float(np.mean(fold_event_lead)),
                        "n_folds": int(len(fold_specs)),
                    }
                )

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
        c
        for c in candidates
        if c["specificity"] >= min_spec and c["event_far"] <= max_event_far and c["event_sensitivity"] >= min_event_sens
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


def load_main_results():
    if not os.path.exists(MAIN_RESULTS_PATH):
        return {}
    with open(MAIN_RESULTS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {item["patient_id"]: item for item in data.get("results", [])}


def build_comparison(results, main_results):
    per_patient = []
    for r in results:
        pid = r["patient_id"]
        main_item = main_results.get(pid)
        if not main_item:
            continue
        no_post = r["test_results"]
        with_post = main_item.get("test_results", {})
        deltas = {}
        for key in PRIMARY_METRICS:
            if key in with_post and key in no_post:
                deltas[key] = float(no_post[key] - with_post[key])
        per_patient.append(
            {
                "patient_id": pid,
                "with_postprocess": with_post,
                "without_postprocess": no_post,
                "delta_without_minus_with": deltas,
            }
        )

    mean_with = {}
    mean_without = {}
    mean_delta = {}
    if per_patient:
        for key in PRIMARY_METRICS:
            with_vals = [item["with_postprocess"][key] for item in per_patient if key in item["with_postprocess"]]
            without_vals = [item["without_postprocess"][key] for item in per_patient if key in item["without_postprocess"]]
            if with_vals:
                mean_with[key] = float(np.mean(with_vals))
            if without_vals:
                mean_without[key] = float(np.mean(without_vals))
            if with_vals and without_vals and len(with_vals) == len(without_vals):
                mean_delta[key] = float(np.mean(np.array(without_vals) - np.array(with_vals)))

    return {
        "main_results_path": MAIN_RESULTS_PATH if main_results else None,
        "per_patient": per_patient,
        "mean_with_postprocess": mean_with,
        "mean_without_postprocess": mean_without,
        "mean_delta_without_minus_with": mean_delta,
    }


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

    pred = (proba >= best_thr).astype(int)
    sample_sens, spec = sample_metrics(pred, y_te)
    comfort = compute_comfort([hf["electrode"] for hf in decoded["hyper_features"]])
    try:
        auc = roc_auc_score(y_te, proba)
    except Exception:
        auc = 0.5

    _, pred_per_rec, labels_per_rec = predict_records_with_optional_post(
        clf,
        sc,
        decoded,
        test_data,
        best_thr,
        None,
        None,
    )
    event_sens, event_far, event_lead = compute_event_metrics(pred_per_rec, labels_per_rec)

    test_results = {
        "sample_sensitivity": float(sample_sens),
        "specificity": float(spec),
        "comfort": float(comfort),
        "auc": float(auc),
        "event_sensitivity": float(event_sens),
        "event_far": float(event_far),
        "event_lead": float(event_lead),
    }
    print(
        f"  SampleSens:{sample_sens:.4f} Spec:{spec:.4f} Comfort:{comfort:.4f} "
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
            "apply_postprocess_on_test": False,
        },
        "validation_choice": chosen,
        "test_results": test_results,
    }


def main():
    print("=" * 60)
    print("Exp3 RF Real-Lead Main - No Postprocess Only")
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

    save_all(
        results,
        FIG_DIR,
        title_evo="Exp3 RF Real-Lead No-Post Evolution",
        title_cmp="Exp3 RF Real-Lead No-Post Results",
        title_tbl="Exp3 RF Real-Lead No-Post Summary",
    )
    plot_all_patients_topomap(results, INTERP_DIR)
    plot_all_patients_summary_table(results, INTERP_DIR)

    mean_results = {
        metric: float(np.mean([r["test_results"][metric] for r in results]))
        for metric in PRIMARY_METRICS
    }
    mean_results["sample_sensitivity"] = float(np.mean([r["test_results"]["sample_sensitivity"] for r in results]))

    main_results = load_main_results()
    comparison = build_comparison(results, main_results)

    with open(os.path.join(OUTPUT_DIR, "results.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "timestamp": datetime.now().isoformat(),
                "experiment": "exp3_rf_reallead_main_no_post",
                "patients": RUN_PIDS,
                "results": [
                    {
                        "patient_id": r["patient_id"],
                        "params": r["params"],
                        "validation_choice": r["validation_choice"],
                        "test_results": r["test_results"],
                    }
                    for r in results
                ],
                "mean_results": mean_results,
                "comparison_to_existing_main": comparison,
            },
            f,
            indent=2,
        )

    print("\nMean results:")
    for metric in ["sample_sensitivity"] + PRIMARY_METRICS:
        print(f"  {metric}: {mean_results[metric]:.4f}")
    print(f"\n[OK] Results saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
