#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Event-focused parameter tuning for post-processing.

Design choices:
- Tune on a patient cohort disjoint from the current main report cohort.
- Keep sample-level specificity as an auxiliary metric.
- Do not use sample-level sensitivity.
- Optimize event_sensitivity and event_far, with specificity as a mild preference.
- Save best parameters and all figures to disk.

Outputs:
- results/tune_params_event_lowfar_disjoint5/best_params.json
- results/tune_params_event_lowfar_disjoint5/*.png
"""
import itertools
import json
import os
import time
import warnings
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import differential_evolution
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

from data_loader import process_patient
from evaluator import BaseEvaluator, EvaluatorNoPost
from nsga2 import NSGA2Optimizer
from postprocessor import PostProcessor, compute_event_metrics
from seizure_config import BASE_DIR

warnings.filterwarnings("ignore")

OUTPUT_DIR = os.path.join(BASE_DIR, "results", "tune_params_event_lowfar_disjoint5")
CACHE_DIR = os.path.join(BASE_DIR, "cache")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Keep tuning patients disjoint from the current exp3_rf_reallead_main report cohort:
# current main cohort = chb01, chb03, chb04, chb05, chb06
TUNE_PIDS = ["chb07", "chb08", "chb09", "chb10", "chb11"]
MAIN_REPORT_PIDS = ["chb01", "chb03", "chb04", "chb05", "chb06"]

PARAM_BOUNDS = {
    "clf_threshold": (0.10, 0.80),
    "fp_threshold": (0.10, 1.00),
    "fp_window": (1, 6),
}
GRID = {
    "clf_threshold": [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60],
    "fp_threshold": [0.20, 0.33, 0.50, 0.67, 0.80, 1.00],
    "fp_window": [1, 2, 3, 4, 5, 6],
}
N_RANDOM = 500
TARGET_MAX_EVENT_FAR = 2.0
MIN_TARGET_EVENT_SENS = 0.5
METHOD_COLORS = {
    "Grid Search": "#1565C0",
    "Random Search": "#EF6C00",
    "Differential Evolution": "#2E7D32",
}


def build_rf(y_train):
    weights = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
    class_weight = {int(c): w for c, w in zip(np.unique(y_train), weights)}
    return RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight=class_weight,
        random_state=42,
        n_jobs=1,
    )


def collect_validation_probabilities(pid):
    result = process_patient(pid, CACHE_DIR)
    if result is None:
        return None

    train_data, val_data, _, _ = result
    evaluator = EvaluatorNoPost(train_data, val_data)
    optimizer = NSGA2Optimizer()
    pareto, _ = optimizer.evolve(evaluator.evaluate)

    valid = [
        ind for ind in pareto
        if not (ind.fitness[0] >= 0.99 and ind.fitness[1] >= 0.99)
    ]
    if not valid:
        valid = pareto
    if not valid:
        return None

    best = max(
        valid,
        key=lambda ind: (1 - ind.fitness[0]) * 0.5 + (1 - ind.fitness[1]) * 0.35 + (1 - ind.fitness[2]) * 0.15,
    )
    decoded = best.decode()

    base_eval = BaseEvaluator(train_data, val_data)
    X_tr, y_tr = base_eval.get_features(train_data, decoded)
    X_va, y_va = base_eval.get_features(val_data, decoded)
    if len(X_tr) == 0 or len(X_va) == 0:
        return None
    if np.sum(y_va) < 2 or (len(y_va) - np.sum(y_va)) < 2:
        return None

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    clf = build_rf(y_tr)
    clf.fit(X_tr_s, y_tr)

    prob_per_rec, _, labels_per_rec = base_eval.predict_records(
        clf, scaler, val_data, decoded, use_post=False
    )
    if not prob_per_rec:
        return None

    return {
        "patient_id": pid,
        "decoded": decoded,
        "prob_per_rec": prob_per_rec,
        "labels_per_rec": labels_per_rec,
        "flat_labels": np.hstack(labels_per_rec),
        "flat_proba": np.hstack(prob_per_rec),
    }


def compute_sample_specificity(pred_flat, labels_flat):
    tn = np.sum((pred_flat == 0) & (labels_flat == 0))
    fp = np.sum((pred_flat == 1) & (labels_flat == 0))
    return float(tn / (tn + fp + 1e-10))


def composite_score(event_sens, event_far, sample_spec):
    far_gap = max(0.0, event_far - TARGET_MAX_EVENT_FAR)
    sens_gap = max(0.0, MIN_TARGET_EVENT_SENS - event_sens)

    # FAR is the primary optimization target.
    far_term = 1.0 / (1.0 + event_far)
    base = (far_term ** 2.2) * (0.55 + 0.45 * max(event_sens, 0.0)) * (0.75 + 0.25 * sample_spec)

    if far_gap == 0.0 and sens_gap == 0.0:
        return float(base + 0.15 * sample_spec)

    penalty = 1.0 + 2.5 * far_gap + 1.5 * sens_gap
    return float(base / penalty)


def evaluate_params(dataset, clf_thr, fp_thr, fp_win):
    fp_win = max(1, int(round(fp_win)))
    patient_metrics = []

    for item in dataset:
        pp = PostProcessor(threshold=fp_thr, window_size=fp_win)
        pred_per_rec = []
        for rec_proba in item["prob_per_rec"]:
            pred_raw = (rec_proba >= clf_thr).astype(float)
            pred_per_rec.append(pp.apply_firing_power(pred_raw))

        pred_flat = np.hstack(pred_per_rec)
        labels_flat = item["flat_labels"]
        event_sens, event_far, _ = compute_event_metrics(pred_per_rec, item["labels_per_rec"])
        sample_spec = compute_sample_specificity(pred_flat, labels_flat)
        score = composite_score(event_sens, event_far, sample_spec)
        patient_metrics.append(
            {
                "patient_id": item["patient_id"],
                "event_sensitivity": event_sens,
                "event_far": event_far,
                "sample_specificity": sample_spec,
                "score": score,
            }
        )

    return {
        "event_sensitivity": float(np.mean([m["event_sensitivity"] for m in patient_metrics])),
        "event_far": float(np.mean([m["event_far"] for m in patient_metrics])),
        "sample_specificity": float(np.mean([m["sample_specificity"] for m in patient_metrics])),
        "score": float(np.mean([m["score"] for m in patient_metrics])),
        "per_patient": patient_metrics,
    }


def run_grid_search(dataset):
    records = []
    start = time.time()
    for clf_thr, fp_thr, fp_win in itertools.product(
        GRID["clf_threshold"], GRID["fp_threshold"], GRID["fp_window"]
    ):
        metrics = evaluate_params(dataset, clf_thr, fp_thr, fp_win)
        records.append(
            {
                "clf_thr": float(clf_thr),
                "fp_thr": float(fp_thr),
                "fp_win": int(fp_win),
                **{k: v for k, v in metrics.items() if k != "per_patient"},
            }
        )
    best = max(records, key=lambda r: r["score"])
    return {"best": best, "records": records, "time": time.time() - start, "n_evals": len(records)}


def run_random_search(dataset):
    records = []
    best_curve = []
    current_best = -1.0
    rng = np.random.default_rng(42)
    start = time.time()
    for _ in range(N_RANDOM):
        clf_thr = rng.uniform(*PARAM_BOUNDS["clf_threshold"])
        fp_thr = rng.uniform(*PARAM_BOUNDS["fp_threshold"])
        fp_win = int(rng.integers(PARAM_BOUNDS["fp_window"][0], PARAM_BOUNDS["fp_window"][1] + 1))
        metrics = evaluate_params(dataset, clf_thr, fp_thr, fp_win)
        record = {
            "clf_thr": float(clf_thr),
            "fp_thr": float(fp_thr),
            "fp_win": int(fp_win),
            **{k: v for k, v in metrics.items() if k != "per_patient"},
        }
        records.append(record)
        current_best = max(current_best, record["score"])
        best_curve.append(current_best)
    best = max(records, key=lambda r: r["score"])
    return {
        "best": best,
        "records": records,
        "time": time.time() - start,
        "n_evals": len(records),
        "best_curve": best_curve,
    }


def run_differential_evolution(dataset):
    history = []
    best_curve = []
    current_best = -1.0
    start = time.time()

    def objective(x):
        nonlocal current_best
        metrics = evaluate_params(dataset, x[0], x[1], x[2])
        record = {
            "clf_thr": float(x[0]),
            "fp_thr": float(x[1]),
            "fp_win": int(round(x[2])),
            **{k: v for k, v in metrics.items() if k != "per_patient"},
        }
        history.append(record)
        current_best = max(current_best, record["score"])
        best_curve.append(current_best)
        return -record["score"]

    result = differential_evolution(
        objective,
        [PARAM_BOUNDS["clf_threshold"], PARAM_BOUNDS["fp_threshold"], (1.0, 6.0)],
        maxiter=30,
        popsize=10,
        seed=42,
        tol=1e-4,
        mutation=(0.5, 1.0),
        recombination=0.7,
        polish=True,
    )
    best_metrics = evaluate_params(dataset, result.x[0], result.x[1], result.x[2])
    best = {
        "clf_thr": float(result.x[0]),
        "fp_thr": float(result.x[1]),
        "fp_win": int(round(result.x[2])),
        **{k: v for k, v in best_metrics.items() if k != "per_patient"},
    }
    return {
        "best": best,
        "records": history,
        "time": time.time() - start,
        "n_evals": len(history),
        "best_curve": best_curve,
    }


def save_best_params(results_by_method):
    best_method = max(results_by_method, key=lambda m: results_by_method[m]["best"]["score"])
    best = results_by_method[best_method]["best"]
    payload = {
        "timestamp": datetime.now().isoformat(),
        "tuning_patients": TUNE_PIDS,
        "excluded_main_report_patients": MAIN_REPORT_PIDS,
        "best_method": best_method,
        "clf_threshold": round(best["clf_thr"], 4),
        "fp_threshold": round(best["fp_thr"], 4),
        "fp_window": int(best["fp_win"]),
        "avg_event_sensitivity": round(best["event_sensitivity"], 4),
        "avg_event_far": round(best["event_far"], 4),
        "avg_sample_specificity": round(best["sample_specificity"], 4),
        "composite_score": round(best["score"], 4),
        "all_methods": {
            method: {
                "best_event_sensitivity": round(data["best"]["event_sensitivity"], 4),
                "best_event_far": round(data["best"]["event_far"], 4),
                "best_sample_specificity": round(data["best"]["sample_specificity"], 4),
                "best_score": round(data["best"]["score"], 4),
                "n_evals": data["n_evals"],
                "time_sec": round(data["time"], 2),
            }
            for method, data in results_by_method.items()
        },
    }
    path = os.path.join(OUTPUT_DIR, "best_params.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    return best_method, best, path


def plot_method_comparison(results_by_method):
    methods = list(results_by_method.keys())
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Best Metrics by Tuning Method", fontweight="bold")
    metrics = [
        ("event_sensitivity", "Avg Event Sensitivity", "#1565C0"),
        ("event_far", "Avg Event FAR (/h)", "#D84315"),
        ("sample_specificity", "Avg Sample Specificity", "#2E7D32"),
    ]
    for ax, (key, title, color) in zip(axes, metrics):
        values = [results_by_method[m]["best"][key] for m in methods]
        bars = ax.bar(methods, values, color=color, edgecolor="black", alpha=0.85)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{value:.3f}", ha="center", va="bottom", fontsize=9)
        ax.set_title(title)
        ax.grid(True, alpha=0.3, axis="y")
        ax.tick_params(axis="x", labelrotation=15)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "01_method_comparison.png"), dpi=150, bbox_inches="tight")
    plt.close()


def plot_convergence(results_by_method):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    fig.suptitle("Convergence of Search Methods", fontweight="bold")
    for ax, method in zip(axes, ["Random Search", "Differential Evolution"]):
        curve = results_by_method[method]["best_curve"]
        ax.plot(curve, color=METHOD_COLORS[method], lw=2)
        ax.set_title(method)
        ax.set_xlabel("Evaluation")
        ax.set_ylabel("Best Composite Score")
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "02_convergence.png"), dpi=150, bbox_inches="tight")
    plt.close()


def plot_grid_heatmaps(grid_records, best_win):
    clf_values = GRID["clf_threshold"]
    fp_values = GRID["fp_threshold"]
    metric_specs = [
        ("event_sensitivity", "Event Sensitivity", "Blues"),
        ("event_far", "Event FAR (/h)", "Reds_r"),
        ("sample_specificity", "Sample Specificity", "Greens"),
        ("score", "Composite Score", "Purples"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"Grid Search Heatmaps at fp_window={best_win}", fontweight="bold")
    for ax, (metric, title, cmap) in zip(axes.flatten(), metric_specs):
        heat = np.zeros((len(fp_values), len(clf_values)))
        for record in grid_records:
            if record["fp_win"] == best_win:
                i = fp_values.index(record["fp_thr"])
                j = clf_values.index(record["clf_thr"])
                heat[i, j] = record[metric]
        im = ax.imshow(heat, cmap=cmap, aspect="auto", origin="lower")
        plt.colorbar(im, ax=ax)
        ax.set_title(title)
        ax.set_xlabel("clf_threshold")
        ax.set_ylabel("fp_threshold")
        ax.set_xticks(range(len(clf_values)))
        ax.set_xticklabels(clf_values, rotation=45, fontsize=8)
        ax.set_yticks(range(len(fp_values)))
        ax.set_yticklabels(fp_values, fontsize=8)
        for i in range(len(fp_values)):
            for j in range(len(clf_values)):
                value = heat[i, j]
                color = "white" if title != "Event FAR (/h)" and value > 0.6 else "black"
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=7, color=color)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "03_heatmap.png"), dpi=150, bbox_inches="tight")
    plt.close()


def plot_event_space(results_by_method):
    fig, ax = plt.subplots(figsize=(8, 6.5))
    for method, data in results_by_method.items():
        records = data["records"]
        ax.scatter(
            [r["event_far"] for r in records],
            [r["event_sensitivity"] for r in records],
            s=12,
            alpha=0.25,
            color=METHOD_COLORS[method],
            label=method,
        )
        best = data["best"]
        ax.scatter(
            best["event_far"],
            best["event_sensitivity"],
            s=220,
            marker="*",
            color=METHOD_COLORS[method],
            edgecolors="black",
            linewidths=0.8,
            zorder=7,
        )
    ax.set_xlabel("Event FAR (/h)")
    ax.set_ylabel("Event Sensitivity")
    ax.set_ylim(0, 1.0)
    ax.set_xlim(left=0.0)
    ax.set_title("Event-Level Search Space")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "04_event_space.png"), dpi=150, bbox_inches="tight")
    plt.close()


def plot_per_patient_metrics(dataset, best):
    per_patient = evaluate_params(dataset, best["clf_thr"], best["fp_thr"], best["fp_win"])["per_patient"]
    patient_ids = [m["patient_id"] for m in per_patient]
    x = np.arange(len(per_patient))
    width = 0.25
    fig, ax = plt.subplots(figsize=(12, 5))
    b1 = ax.bar(x - width, [m["event_sensitivity"] for m in per_patient], width, label="Event Sensitivity", color="#1565C0", edgecolor="black")
    b2 = ax.bar(x, [m["event_far"] for m in per_patient], width, label="Event FAR (/h)", color="#D84315", edgecolor="black")
    b3 = ax.bar(x + width, [m["sample_specificity"] for m in per_patient], width, label="Sample Specificity", color="#2E7D32", edgecolor="black")
    for bars in (b1, b2, b3):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(patient_ids)
    ax.set_ylabel("Metric Value")
    ax.set_title(
        f"Per-Patient Metrics Under Best Params\nclf={best['clf_thr']:.3f}, fp_thr={best['fp_thr']:.3f}, fp_win={best['fp_win']}"
    )
    ax.grid(True, alpha=0.3, axis="y")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "05_per_patient_metrics.png"), dpi=150, bbox_inches="tight")
    plt.close()


def plot_efficiency(results_by_method):
    methods = list(results_by_method.keys())
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Tuning Method Efficiency", fontweight="bold")
    specs = [
        ("n_evals", "Evaluations", "{:.0f}"),
        ("time", "Time (s)", "{:.1f}"),
        ("score", "Best Composite Score", "{:.4f}"),
    ]
    for ax, (key, ylabel, fmt) in zip(axes, specs):
        values = [results_by_method[m]["best"][key] if key == "score" else results_by_method[m][key] for m in methods]
        bars = ax.bar(methods, values, color=[METHOD_COLORS[m] for m in methods], edgecolor="black", alpha=0.85)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), fmt.format(value), ha="center", va="bottom", fontsize=9)
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3, axis="y")
        ax.tick_params(axis="x", labelrotation=15)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "06_efficiency.png"), dpi=150, bbox_inches="tight")
    plt.close()


def plot_parameter_relationship(x_values, metrics_list, x_label, title, best_x, save_name, xticks=None):
    fig, axes = plt.subplots(3, 1, figsize=(9, 10), sharex=True)
    fig.suptitle(title, fontweight="bold")

    axes[0].plot(x_values, [m["event_sensitivity"] for m in metrics_list], "o-", color="#1565C0", lw=2)
    axes[0].axvline(best_x, color="#2E7D32", ls="--", lw=1.5)
    axes[0].set_ylabel("Event Sensitivity")
    axes[0].set_ylim(0, 1.05)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(x_values, [m["event_far"] for m in metrics_list], "s-", color="#D84315", lw=2)
    axes[1].axvline(best_x, color="#2E7D32", ls="--", lw=1.5)
    axes[1].set_ylabel("Event FAR (/h)")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(x_values, [m["sample_specificity"] for m in metrics_list], "^-", color="#2E7D32", lw=2, label="Sample Specificity")
    axes[2].plot(x_values, [m["score"] for m in metrics_list], "d--", color="#6A1B9A", lw=2, label="Composite Score")
    axes[2].axvline(best_x, color="#2E7D32", ls="--", lw=1.5, label=f"Best={best_x}")
    axes[2].set_xlabel(x_label)
    axes[2].set_ylabel("Specificity / Score")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()
    if xticks is not None:
        axes[2].set_xticks(xticks)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, save_name), dpi=150, bbox_inches="tight")
    plt.close()


def plot_tradeoff_curve(metrics_list, param_values, best_metrics):
    fig, ax = plt.subplots(figsize=(7, 6.5))
    ax.plot([m["event_far"] for m in metrics_list], [m["event_sensitivity"] for m in metrics_list], "o-", color="#1565C0", lw=2)
    for idx in range(0, len(param_values), 5):
        ax.annotate(f"{param_values[idx]:.2f}", ([metrics_list[idx]["event_far"]][0], [metrics_list[idx]["event_sensitivity"]][0]), textcoords="offset points", xytext=(5, 4), fontsize=8)
    ax.scatter(best_metrics["event_far"], best_metrics["event_sensitivity"], s=220, marker="*", color="red", zorder=8, label="Best params")
    ax.set_xlabel("Event FAR (/h)")
    ax.set_ylabel("Event Sensitivity")
    ax.set_xlim(left=0.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_title("Tradeoff Curve When Sweeping clf_threshold")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "10_tradeoff_curve.png"), dpi=150, bbox_inches="tight")
    plt.close()


def main():
    print("=" * 60, flush=True)
    print(f"Event-focused tuning on disjoint cohort: {TUNE_PIDS}", flush=True)
    print(f"Current main-report cohort (excluded): {MAIN_REPORT_PIDS}", flush=True)
    print("=" * 60, flush=True)

    dataset = []
    for idx, pid in enumerate(TUNE_PIDS, start=1):
        print(f"[{idx}/{len(TUNE_PIDS)}] Collecting validation probabilities for {pid} ...", flush=True)
        item = collect_validation_probabilities(pid)
        if item is None:
            print(f"  Skipped: {pid}", flush=True)
            continue
        print(
            f"  Collected: flat_n={len(item['flat_labels'])}, preictal={int(item['flat_labels'].sum())}, records={len(item['prob_per_rec'])}",
            flush=True,
        )
        dataset.append(item)

    if not dataset:
        raise RuntimeError("No valid tuning patients were collected.")

    results_by_method = {
        "Grid Search": run_grid_search(dataset),
        "Random Search": run_random_search(dataset),
        "Differential Evolution": run_differential_evolution(dataset),
    }
    best_method, best, best_json_path = save_best_params(results_by_method)

    print("=" * 60, flush=True)
    print(f"Best method: {best_method}", flush=True)
    print(f"clf_threshold = {best['clf_thr']:.4f}", flush=True)
    print(f"fp_threshold  = {best['fp_thr']:.4f}", flush=True)
    print(f"fp_window     = {best['fp_win']}", flush=True)
    print(f"avg_event_sensitivity = {best['event_sensitivity']:.4f}", flush=True)
    print(f"avg_event_far         = {best['event_far']:.4f}", flush=True)
    print(f"avg_sample_specificity = {best['sample_specificity']:.4f}", flush=True)
    print(f"composite_score       = {best['score']:.4f}", flush=True)
    print(f"Saved best params: {best_json_path}", flush=True)
    print("=" * 60, flush=True)

    plot_method_comparison(results_by_method)
    plot_convergence(results_by_method)
    plot_grid_heatmaps(results_by_method["Grid Search"]["records"], best["fp_win"])
    plot_event_space(results_by_method)
    plot_per_patient_metrics(dataset, best)
    plot_efficiency(results_by_method)

    clf_sweep = np.linspace(0.10, 0.80, 30)
    clf_metrics = [evaluate_params(dataset, c, best["fp_thr"], best["fp_win"]) for c in clf_sweep]
    plot_parameter_relationship(
        clf_sweep,
        clf_metrics,
        "clf_threshold",
        f"Parameter vs Metrics: clf_threshold\n(fp_thr={best['fp_thr']:.3f}, fp_win={best['fp_win']})",
        best["clf_thr"],
        "07_clf_threshold_sweep.png",
    )

    fp_sweep = np.linspace(0.10, 1.00, 30)
    fp_metrics = [evaluate_params(dataset, best["clf_thr"], f, best["fp_win"]) for f in fp_sweep]
    plot_parameter_relationship(
        fp_sweep,
        fp_metrics,
        "fp_threshold",
        f"Parameter vs Metrics: fp_threshold\n(clf_thr={best['clf_thr']:.3f}, fp_win={best['fp_win']})",
        best["fp_thr"],
        "08_fp_threshold_sweep.png",
    )

    win_sweep = list(range(1, 7))
    win_metrics = [evaluate_params(dataset, best["clf_thr"], best["fp_thr"], w) for w in win_sweep]
    plot_parameter_relationship(
        win_sweep,
        win_metrics,
        "fp_window",
        f"Parameter vs Metrics: fp_window\n(clf_thr={best['clf_thr']:.3f}, fp_thr={best['fp_thr']:.3f})",
        best["fp_win"],
        "09_fp_window_sweep.png",
        xticks=win_sweep,
    )

    plot_tradeoff_curve(clf_metrics, clf_sweep, evaluate_params(dataset, best["clf_thr"], best["fp_thr"], best["fp_win"]))

    print(f"All outputs saved to: {OUTPUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
