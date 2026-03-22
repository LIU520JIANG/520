#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run_method_comparison.py

Fair baseline/method comparison aligned with the current main experiment:
- Ours: NSGA-II + RF + patient-specific real-lead configuration
- Baseline 1: RF on all features
- Baseline 2: Logistic Regression on all features
- Baseline 3: SVM on all features

All baselines use:
- same patient splits
- same train/val/test partition
- same preprocessing cache from data_loader
- same validation-stage calibration targets based on event metrics
"""
import json
import os
import time
import warnings
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_class_weight

from data_loader import process_patient
from postprocessor import PostProcessor, compute_event_metrics
from seizure_config import BASE_DIR, PATIENTS

warnings.filterwarnings("ignore")


OUTPUT_DIR = os.path.join(BASE_DIR, "results", "method_comparison")
CACHE_DIR = os.path.join(BASE_DIR, "cache")
FIG_DIR = os.path.join(OUTPUT_DIR, "figures")
for d in [OUTPUT_DIR, FIG_DIR]:
    os.makedirs(d, exist_ok=True)

OURS_RESULT_PATH = os.path.join(BASE_DIR, "results", "exp3_rf_reallead_main", "results.json")
RUN_PIDS = [p for p in PATIENTS[:6] if p != "chb02"][:5]
PRIMARY_METRICS = ["event_sensitivity", "specificity", "auc", "event_far", "event_lead"]


def build_rf(y_train):
    weights = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
    cw = {int(c): w for c, w in zip(np.unique(y_train), weights)}
    return RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight=cw,
        random_state=42,
        n_jobs=1,
    )


def build_lr():
    return LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42,
        C=1.0,
    )


def build_svm():
    return SVC(
        class_weight="balanced",
        kernel="rbf",
        C=1.0,
        gamma="scale",
        probability=True,
        random_state=42,
    )


def instantiate_clf(clf_builder, y_train):
    if clf_builder is build_rf:
        return clf_builder(y_train)
    return clf_builder()


def sample_specificity(pred, true):
    pred = np.asarray(pred, dtype=int)
    true = np.asarray(true, dtype=int)
    tn = np.sum((pred == 0) & (true == 0))
    fp = np.sum((pred == 1) & (true == 0))
    return float(tn / (tn + fp + 1e-10))


def get_all_features(data_list, preferred_order=None):
    if preferred_order is None:
        preferred_order = [30, 20, 40, 10]
    xs, ys = [], []
    for seizure in data_list:
        for w in preferred_order:
            if w in seizure["features"]:
                feats, labels = seizure["features"][w]
                xs.append(feats)
                ys.append(labels)
                break
    if not xs:
        return np.array([]), np.array([])
    return np.vstack(xs), np.hstack(ys)


def predict_records(clf, scaler, records, clf_thr, fp_thr, fp_win, preferred_order=None):
    if preferred_order is None:
        preferred_order = [30, 20, 40, 10]
    pred_per_rec, labels_per_rec, prob_per_rec = [], [], []
    post = PostProcessor(threshold=fp_thr, window_size=fp_win)
    for rec in records:
        for w in preferred_order:
            if w in rec["features"]:
                x_rec, y_rec = rec["features"][w]
                x_rec_s = scaler.transform(x_rec)
                p_rec = clf.predict_proba(x_rec_s)[:, 1]
                pred_raw = (p_rec >= clf_thr).astype(float)
                pred = post.process(pred_raw)
                prob_per_rec.append(p_rec)
                pred_per_rec.append(pred)
                labels_per_rec.append(y_rec)
                break
    return prob_per_rec, pred_per_rec, labels_per_rec


def calibrate_thresholds(clf_builder, x_train, y_train, x_val, y_val, val_records):
    scaler = StandardScaler()
    x_train_s = scaler.fit_transform(x_train)
    x_val_s = scaler.transform(x_val)
    clf = instantiate_clf(clf_builder, y_train)
    clf.fit(x_train_s, y_train)

    candidates = []
    for clf_thr in np.arange(0.35, 0.91, 0.05):
        for fp_thr in [0.40, 0.50, 0.60, 0.70, 0.80]:
            for fp_win in [1, 2, 3, 5, 7]:
                _, pred_per_rec, labels_per_rec = predict_records(
                    clf, scaler, val_records, float(clf_thr), float(fp_thr), int(fp_win)
                )
                if not pred_per_rec:
                    continue
                pred = np.hstack(pred_per_rec)
                true = np.hstack(labels_per_rec)
                spec = sample_specificity(pred, true)
                event_sens, event_far, event_lead = compute_event_metrics(pred_per_rec, labels_per_rec)
                candidates.append({
                    "clf_threshold": float(clf_thr),
                    "fp_threshold": float(fp_thr),
                    "fp_window": int(fp_win),
                    "specificity": float(spec),
                    "event_sensitivity": float(event_sens),
                    "event_far": float(event_far),
                    "event_lead": float(event_lead),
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
        }

    feasible = [
        c for c in candidates
        if c["specificity"] >= 0.70 and c["event_far"] <= 3.0 and c["event_sensitivity"] >= 0.50
    ]
    if feasible:
        return min(feasible, key=lambda c: (c["event_far"], -c["event_sensitivity"], -c["specificity"]))

    return min(
        candidates,
        key=lambda c: (
            max(0.0, c["event_far"] - 3.0),
            max(0.0, 0.70 - c["specificity"]),
            max(0.0, 0.50 - c["event_sensitivity"]),
            c["event_far"],
            -c["specificity"],
        ),
    )


def evaluate_baseline(clf_builder, train_data, val_data, test_data):
    x_tr, y_tr = get_all_features(train_data)
    x_va, y_va = get_all_features(val_data)
    x_te, y_te = get_all_features(test_data)
    if len(x_tr) == 0 or len(x_va) == 0 or len(x_te) == 0:
        return None

    chosen = calibrate_thresholds(clf_builder, x_tr, y_tr, x_va, y_va, val_data)

    x_tv = np.vstack([x_tr, x_va])
    y_tv = np.hstack([y_tr, y_va])
    scaler = StandardScaler()
    x_tv_s = scaler.fit_transform(x_tv)
    x_te_s = scaler.transform(x_te)
    clf = instantiate_clf(clf_builder, y_tv)
    clf.fit(x_tv_s, y_tv)

    proba = clf.predict_proba(x_te_s)[:, 1]
    pred_raw = (proba >= chosen["clf_threshold"]).astype(float)
    pred = PostProcessor(
        threshold=chosen["fp_threshold"],
        window_size=chosen["fp_window"],
    ).process(pred_raw)

    spec = sample_specificity(pred, y_te)
    try:
        auc = roc_auc_score(y_te, proba)
    except Exception:
        auc = 0.5

    _, pred_per_rec, labels_per_rec = predict_records(
        clf,
        scaler,
        test_data,
        chosen["clf_threshold"],
        chosen["fp_threshold"],
        chosen["fp_window"],
    )
    event_sens, event_far, event_lead = compute_event_metrics(pred_per_rec, labels_per_rec)

    return {
        "specificity": float(spec),
        "auc": float(auc),
        "event_sensitivity": float(event_sens),
        "event_far": float(event_far),
        "event_lead": float(event_lead),
        "calibration": chosen,
    }


def load_ours_results():
    if not os.path.exists(OURS_RESULT_PATH):
        raise FileNotFoundError(f"Missing current main result file: {OURS_RESULT_PATH}")
    with open(OURS_RESULT_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {item["patient_id"]: item["test_results"] for item in data.get("results", [])}


def run_patient_comparison(pid):
    result = process_patient(pid, CACHE_DIR)
    if result is None:
        return None
    train_data, val_data, test_data, _ = result

    print(f"  Split -> train:{len(train_data)} val:{len(val_data)} test:{len(test_data)}")
    rf_result = evaluate_baseline(build_rf, train_data, val_data, test_data)
    lr_result = evaluate_baseline(build_lr, train_data, val_data, test_data)
    svm_result = evaluate_baseline(build_svm, train_data, val_data, test_data)

    if rf_result:
        print(
            f"  RF(all): EventSens={rf_result['event_sensitivity']:.3f} "
            f"Spec={rf_result['specificity']:.3f} AUC={rf_result['auc']:.3f} "
            f"FAR={rf_result['event_far']:.2f}/h"
        )
    if lr_result:
        print(
            f"  LR:      EventSens={lr_result['event_sensitivity']:.3f} "
            f"Spec={lr_result['specificity']:.3f} AUC={lr_result['auc']:.3f} "
            f"FAR={lr_result['event_far']:.2f}/h"
        )
    if svm_result:
        print(
            f"  SVM:     EventSens={svm_result['event_sensitivity']:.3f} "
            f"Spec={svm_result['specificity']:.3f} AUC={svm_result['auc']:.3f} "
            f"FAR={svm_result['event_far']:.2f}/h"
        )

    return {
        "patient_id": pid,
        "RF_all_features": rf_result,
        "LR_all_features": lr_result,
        "SVM_all_features": svm_result,
    }


def avg_metric(result_list, key):
    values = [item.get(key, 0.0) for item in result_list if item]
    return float(np.mean(values)) if values else 0.0


def plot_summary(summary):
    method_labels = list(summary.keys())
    metrics = ["event_sensitivity", "specificity", "auc", "event_far"]
    metric_labels = ["Event Sensitivity", "Specificity", "AUC", "Event FAR (/h)"]
    colors = ["#1565C0", "#FF6B35", "#4CAF50", "#8E44AD"]

    fig, axes = plt.subplots(1, 4, figsize=(20, 5.6))
    fig.suptitle("Method Comparison Aligned with exp3_rf_reallead_main", fontsize=13, fontweight="bold")
    x = np.arange(len(method_labels))

    for ax, metric, title in zip(axes, metrics, metric_labels):
        vals = [summary[m][metric] for m in method_labels]
        bars = ax.bar(x, vals, color=colors, edgecolor="black", alpha=0.85, width=0.65)
        for bar, value in zip(bars, vals):
            label = f"{value:.3f}" if metric != "event_far" else f"{value:.2f}"
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), label, ha="center", va="bottom", fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(method_labels, fontsize=8)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(True, axis="y", alpha=0.25)
        if metric != "event_far":
            ax.set_ylim(0, 1.15)
        bars[0].set_edgecolor("red")
        bars[0].set_linewidth(2.5)

    plt.tight_layout()
    path = os.path.join(FIG_DIR, "01_method_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_per_patient_event_sensitivity(methods, patient_ids):
    colors = ["#1565C0", "#FF6B35", "#4CAF50", "#8E44AD"]
    x = np.arange(len(patient_ids))
    width = 0.2

    fig, ax = plt.subplots(figsize=(12, 6))
    for idx, ((name, lst), color) in enumerate(zip(methods.items(), colors)):
        vals = [item.get("event_sensitivity", 0.0) if item else 0.0 for item in lst]
        ax.bar(x + (idx - 1.5) * width, vals, width, label=name, color=color, edgecolor="black", alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(patient_ids)
    ax.set_ylabel("Event Sensitivity")
    ax.set_ylim(0, 1.15)
    ax.set_title("Per-Patient Event Sensitivity Comparison", fontweight="bold")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    path = os.path.join(FIG_DIR, "02_per_patient_event_sensitivity.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_per_patient_far(methods, patient_ids):
    colors = ["#1565C0", "#FF6B35", "#4CAF50", "#8E44AD"]
    x = np.arange(len(patient_ids))
    width = 0.2

    fig, ax = plt.subplots(figsize=(12, 6))
    for idx, ((name, lst), color) in enumerate(zip(methods.items(), colors)):
        vals = [item.get("event_far", 0.0) if item else 0.0 for item in lst]
        ax.bar(x + (idx - 1.5) * width, vals, width, label=name, color=color, edgecolor="black", alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(patient_ids)
    ax.set_ylabel("Event FAR (/h)")
    ax.set_title("Per-Patient False Alarm Burden Comparison", fontweight="bold")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    path = os.path.join(FIG_DIR, "03_per_patient_event_far.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def main():
    print("=" * 60)
    print("Method Comparison: current main method vs full-feature baselines")
    print("=" * 60)

    ours_results = load_ours_results()
    print(f"[Loaded] exp3_rf_reallead_main results for {len(ours_results)} patients")

    baseline_results = []
    for idx, pid in enumerate(RUN_PIDS, start=1):
        print(f"\n[{idx}/{len(RUN_PIDS)}] {pid}")
        t0 = time.time()
        item = run_patient_comparison(pid)
        if item:
            baseline_results.append(item)
        print(f"  ({time.time() - t0:.1f}s)")

    patient_ids = [item["patient_id"] for item in baseline_results]
    methods = {
        "Ours\n(NSGA-II+RF)": [ours_results.get(pid, {}) for pid in patient_ids],
        "RF\n(all features)": [item["RF_all_features"] for item in baseline_results],
        "LR\n(all features)": [item["LR_all_features"] for item in baseline_results],
        "SVM\n(all features)": [item["SVM_all_features"] for item in baseline_results],
    }

    summary = {}
    print("\n" + "=" * 82)
    print(f"{'Method':<24} {'EventSens':>10} {'Spec':>10} {'AUC':>10} {'FAR(/h)':>10} {'Lead(min)':>10}")
    print("-" * 82)
    for name, lst in methods.items():
        one = {
            metric: avg_metric(lst, metric)
            for metric in PRIMARY_METRICS
        }
        summary[name.replace("\n", " ")] = one
        print(
            f"{name.replace(chr(10), ' '):<24} "
            f"{one['event_sensitivity']:>10.4f} "
            f"{one['specificity']:>10.4f} "
            f"{one['auc']:>10.4f} "
            f"{one['event_far']:>10.4f} "
            f"{one['event_lead']:>10.2f}"
        )
    print("=" * 82)

    out = {
        "timestamp": datetime.now().isoformat(),
        "source_main_experiment": "exp3_rf_reallead_main",
        "patients": patient_ids,
        "summary": summary,
        "per_patient": baseline_results,
        "ours_per_patient": {pid: ours_results.get(pid, {}) for pid in patient_ids},
    }
    out_path = os.path.join(OUTPUT_DIR, "method_comparison_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\n  Saved: {out_path}")

    plot_summary(summary)
    plot_per_patient_event_sensitivity(methods, patient_ids)
    plot_per_patient_far(methods, patient_ids)
    print(f"\n[OK] Method comparison done. Results: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
