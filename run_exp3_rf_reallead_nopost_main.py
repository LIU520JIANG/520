#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run_exp3_rf_reallead_nopost_main.py

No-postprocessing ablation version of the current real-lead main experiment.
It keeps the same pipeline structure as run_exp3_rf_reallead_main.py and only
removes post-processing in validation / testing.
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

from data_loader import process_patient
from evaluator import BaseEvaluator, EvaluatorNoPost
from interpretability import (
    plot_all_patients_summary_table,
    plot_all_patients_topomap,
    run_interpretability,
)
from nsga2 import NSGA2Optimizer
from postprocessor import compute_comfort, compute_event_metrics
from seizure_config import BASE_DIR
from visualizer import save_all

warnings.filterwarnings("ignore")

OUTPUT_DIR = os.path.join(BASE_DIR, "results", "exp3_rf_reallead_nopost_main")
CACHE_DIR = os.path.join(BASE_DIR, "cache")
FIG_DIR = os.path.join(OUTPUT_DIR, "figures")
INTERP_DIR = os.path.join(OUTPUT_DIR, "interpretability")
COMPARE_DIR = os.path.join(OUTPUT_DIR, "comparison_to_withpost")
for d in [OUTPUT_DIR, FIG_DIR, INTERP_DIR]:
    os.makedirs(d, exist_ok=True)
os.makedirs(COMPARE_DIR, exist_ok=True)

RUN_PIDS = ["chb01", "chb03", "chb04", "chb05", "chb06"]
PRIMARY_METRICS = ["specificity", "comfort", "auc", "event_sensitivity", "event_far"]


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


def predict_records_raw(clf, scaler, decoded, data_list):
    ev = BaseEvaluator([], [])
    prob_per_rec, pred_per_rec, labels_per_rec = ev.predict_records(
        clf, scaler, data_list, decoded, use_post=False
    )
    return prob_per_rec, pred_per_rec, labels_per_rec


def calibrate_thresholds_nopost(calib_data, decoded):
    min_spec = 0.70
    max_event_far = 3.0
    min_event_sens = 0.50
    candidates = []
    for thr in np.arange(0.35, 0.91, 0.05):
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

            _, pred_per_rec, labels_per_rec = predict_records_raw(clf_fold, sc_fold, decoded, fold_val)
            if not pred_per_rec:
                continue

            prob_per_rec = []
            pred_per_rec_thr = []
            for prob_rec in ev_fold.predict_records(clf_fold, sc_fold, fold_val, decoded, use_post=False)[0]:
                prob_per_rec.append(prob_rec)
                pred_per_rec_thr.append((prob_rec >= float(thr)).astype(int))

            pred = np.hstack(pred_per_rec_thr)
            true = np.hstack(labels_per_rec)
            _, spec = sample_metrics(pred, true)
            event_sens, event_far, event_lead = compute_event_metrics(pred_per_rec_thr, labels_per_rec)
            fold_specs.append(float(spec))
            fold_event_sens.append(float(event_sens))
            fold_event_far.append(float(event_far))
            fold_event_lead.append(float(event_lead))

        if not fold_specs:
            continue
        candidates.append(
            {
                "clf_threshold": float(thr),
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

    evaluator = EvaluatorNoPost(train_data, val_data)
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

    chosen = calibrate_thresholds_nopost(calib_data, decoded)
    best_thr = chosen["clf_threshold"]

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
    _, spec = sample_metrics(pred, y_te)
    comfort = compute_comfort([hf["electrode"] for hf in decoded["hyper_features"]])
    try:
        auc = roc_auc_score(y_te, proba)
    except Exception:
        auc = 0.5

    prob_per_rec, _, labels_per_rec = predict_records_raw(clf, sc, decoded, test_data)
    pred_per_rec = [(prob_rec >= best_thr).astype(int) for prob_rec in prob_per_rec]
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
        },
        "validation_choice": chosen,
        "test_results": test_results,
    }


def write_results_json(results):
    mean_results = {
        metric: float(np.mean([r["test_results"][metric] for r in results]))
        for metric in PRIMARY_METRICS
    }
    with open(os.path.join(OUTPUT_DIR, "results.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "timestamp": datetime.now().isoformat(),
                "experiment": "exp3_rf_reallead_nopost_main",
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
            },
            f,
            indent=2,
        )
    return mean_results


def load_existing_results():
    path = os.path.join(OUTPUT_DIR, "results.json")
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    results = data.get("results", [])
    return sorted(results, key=lambda r: RUN_PIDS.index(r["patient_id"]))


def make_comparison_artifacts():
    import matplotlib.pyplot as plt

    with_post_path = os.path.join(BASE_DIR, "results", "exp3_rf_reallead_main", "results.json")
    no_post_path = os.path.join(OUTPUT_DIR, "results.json")
    if not (os.path.exists(with_post_path) and os.path.exists(no_post_path)):
        return

    with open(with_post_path, "r", encoding="utf-8") as f:
        with_post = json.load(f)
    with open(no_post_path, "r", encoding="utf-8") as f:
        no_post = json.load(f)

    with_map = {r["patient_id"]: r for r in with_post.get("results", [])}
    no_map = {r["patient_id"]: r for r in no_post.get("results", [])}
    common_pids = [pid for pid in RUN_PIDS if pid in with_map and pid in no_map]
    if not common_pids:
        return

    metrics = PRIMARY_METRICS
    summary = {
        "patients": common_pids,
        "with_post_mean": with_post.get("mean_results", {}),
        "no_post_mean": no_post.get("mean_results", {}),
        "per_patient": [],
    }
    for pid in common_pids:
        entry = {"patient_id": pid, "with_post": {}, "no_post": {}, "delta_no_post_minus_with_post": {}}
        for metric in metrics:
            w = float(with_map[pid]["test_results"].get(metric, 0.0))
            n = float(no_map[pid]["test_results"].get(metric, 0.0))
            entry["with_post"][metric] = w
            entry["no_post"][metric] = n
            entry["delta_no_post_minus_with_post"][metric] = n - w
        summary["per_patient"].append(entry)

    with open(os.path.join(COMPARE_DIR, "comparison.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    x = np.arange(len(common_pids))
    width = 0.38
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.flatten()
    for ax, metric in zip(axes, metrics):
        with_vals = [with_map[pid]["test_results"].get(metric, 0.0) for pid in common_pids]
        no_vals = [no_map[pid]["test_results"].get(metric, 0.0) for pid in common_pids]
        ax.bar(x - width / 2, with_vals, width, label="With post")
        ax.bar(x + width / 2, no_vals, width, label="No post")
        ax.set_xticks(x)
        ax.set_xticklabels(common_pids, rotation=30)
        ax.set_title(metric.replace("_", " ").title())
        ax.grid(axis="y", alpha=0.25)
    axes[len(metrics)].axis("off")
    axes[0].legend(frameon=False)
    fig.suptitle("With vs Without Postprocessing", fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(COMPARE_DIR, "comparison_bars.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    labels = [m.replace("_", "\n") for m in metrics]
    with_means = [float(with_post.get("mean_results", {}).get(m, 0.0)) for m in metrics]
    no_means = [float(no_post.get("mean_results", {}).get(m, 0.0)) for m in metrics]
    idx = np.arange(len(metrics))
    ax.bar(idx - width / 2, with_means, width, label="With post")
    ax.bar(idx + width / 2, no_means, width, label="No post")
    ax.set_xticks(idx)
    ax.set_xticklabels(labels)
    ax.set_title("Mean Metric Comparison")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(COMPARE_DIR, "comparison_mean.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    print("=" * 60)
    print("Exp3 RF Real-Lead No-Post Main")
    print("=" * 60)
    results = load_existing_results()
    done = {r["patient_id"] for r in results}
    for i, pid in enumerate(RUN_PIDS):
        if pid in done:
            print(f"\n[{i + 1}/{len(RUN_PIDS)}] {pid}")
            print("  Skip existing result.")
            continue
        print(f"\n[{i + 1}/{len(RUN_PIDS)}] {pid}")
        t0 = time.time()
        r = run_patient(pid)
        if r:
            results.append(r)
            results = sorted(results, key=lambda item: RUN_PIDS.index(item["patient_id"]))
            write_results_json(results)
        print(f"  ({time.time() - t0:.1f}s)")

    if not results:
        print("No valid results.")
        return

    save_all(results, FIG_DIR, title_evo="Exp3 RF Real-Lead No-Post Evolution", title_cmp="Exp3 RF Real-Lead No-Post Results")
    plot_all_patients_topomap(results, INTERP_DIR)
    plot_all_patients_summary_table(results, INTERP_DIR)

    mean_results = write_results_json(results)
    make_comparison_artifacts()

    print("\nMean results:")
    for metric in PRIMARY_METRICS:
        print(f"  {metric}: {mean_results[metric]:.4f}")
    print(f"\n[OK] Results saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
