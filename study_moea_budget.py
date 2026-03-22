#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Study how MOEA budget affects downstream metrics.

Scope:
- Uses a representative subset from the current main cohort.
- Keeps post-processing parameters fixed to the low-FAR tuned values,
  so the main changing factor is the MOEA search budget.
- Saves JSON summaries and figures without non-ASCII labels.
"""
import json
import os
import random
import time
import warnings
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

from data_loader import process_patient
from evaluator import BaseEvaluator, EvaluatorWithPost, _pick_window, _select_features
from nsga2 import NSGA2Optimizer
from postprocessor import PostProcessor, compute_comfort, compute_event_metrics
from seizure_config import BASE_DIR

warnings.filterwarnings("ignore")

OUTPUT_DIR = os.path.join(BASE_DIR, "results", "study_moea_budget_main3_lowfar")
CACHE_DIR = os.path.join(BASE_DIR, "cache")
LOWFAR_JSON = os.path.join(BASE_DIR, "results", "tune_params_event_lowfar_disjoint5", "best_params.json")
os.makedirs(OUTPUT_DIR, exist_ok=True)

RUN_PIDS = ["chb03", "chb05", "chb06"]
BUDGETS = [
    {"pop_size": 20, "n_generations": 10, "label": "P20_G10"},
    {"pop_size": 20, "n_generations": 20, "label": "P20_G20"},
    {"pop_size": 40, "n_generations": 10, "label": "P40_G10"},
    {"pop_size": 40, "n_generations": 20, "label": "P40_G20"},
]
SEED = 42


def build_rf(y_train):
    weights = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
    class_weight = {int(c): w for c, w in zip(np.unique(y_train), weights)}
    return RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight=class_weight,
        random_state=SEED,
        n_jobs=1,
    )


def sample_specificity(pred, true):
    tn = np.sum((pred == 0) & (true == 0))
    fp = np.sum((pred == 1) & (true == 0))
    return float(tn / (tn + fp + 1e-10))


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
                if X_sel.size == 0:
                    continue
                X_rec_s = scaler.transform(X_sel)
                p_rec = clf.predict_proba(X_rec_s)[:, 1]
                pred_rec = post.process((p_rec >= clf_threshold).astype(float))
                prob_per_rec.append(p_rec)
                pred_per_rec.append(pred_rec)
                labels_per_rec.append(y_rec)
                break
    return prob_per_rec, pred_per_rec, labels_per_rec


def choose_best_individual(pareto):
    valid = [ind for ind in pareto if not (ind.fitness[0] >= 0.99 and ind.fitness[1] >= 0.99)]
    if not valid:
        valid = pareto
    if not valid:
        return None
    return max(
        valid,
        key=lambda ind: (1 - ind.fitness[0]) * 0.5 + (1 - ind.fitness[1]) * 0.35 + (1 - ind.fitness[2]) * 0.15,
    )


def run_one(pid, budget, tuned_params):
    result = process_patient(pid, CACHE_DIR)
    if result is None:
        return None
    train_data, val_data, test_data, _ = result

    random.seed(SEED)
    np.random.seed(SEED)
    evaluator = EvaluatorWithPost(train_data, val_data)
    optimizer = NSGA2Optimizer(
        pop_size=budget["pop_size"],
        n_generations=budget["n_generations"],
    )
    start = time.time()
    pareto, history = optimizer.evolve(evaluator.evaluate)
    elapsed = time.time() - start

    best = choose_best_individual(pareto)
    if best is None:
        return None
    decoded = best.decode()

    ev = BaseEvaluator(train_data + val_data, test_data)
    X_tr, y_tr = ev.get_features(train_data + val_data, decoded)
    X_te, y_te = ev.get_features(test_data, decoded)
    if len(X_tr) == 0 or len(X_te) == 0:
        return None

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)
    clf = build_rf(y_tr)
    clf.fit(X_tr_s, y_tr)
    proba = clf.predict_proba(X_te_s)[:, 1]

    prob_per_rec, pred_per_rec, labels_per_rec = predict_records(
        clf,
        scaler,
        decoded,
        test_data,
        tuned_params["clf_threshold"],
        tuned_params["fp_threshold"],
        tuned_params["fp_window"],
    )
    if not pred_per_rec:
        return None

    pred_flat = np.hstack(pred_per_rec)
    true_flat = np.hstack(labels_per_rec)
    event_sens, event_far, event_lead = compute_event_metrics(pred_per_rec, labels_per_rec)
    try:
        auc = roc_auc_score(y_te, proba)
    except Exception:
        auc = 0.5

    return {
        "patient_id": pid,
        "budget_label": budget["label"],
        "pop_size": budget["pop_size"],
        "n_generations": budget["n_generations"],
        "runtime_sec": float(elapsed),
        "pareto_size": int(len(pareto)),
        "history": history,
        "metrics": {
            "event_sensitivity": float(event_sens),
            "event_far": float(event_far),
            "sample_specificity": sample_specificity(pred_flat, true_flat),
            "comfort": float(compute_comfort([hf["electrode"] for hf in decoded["hyper_features"]])),
            "auc": float(auc),
            "event_lead": float(event_lead),
        },
    }


def plot_overall_metrics(records):
    labels = [b["label"] for b in BUDGETS]
    avg_by_budget = {}
    for label in labels:
        subset = [r for r in records if r["budget_label"] == label]
        avg_by_budget[label] = {
            key: float(np.mean([r["metrics"][key] for r in subset]))
            for key in ["event_sensitivity", "event_far", "sample_specificity", "auc"]
        }

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("MOEA Budget vs Final Metrics", fontweight="bold")
    specs = [
        ("event_sensitivity", "Event Sensitivity", "#1565C0"),
        ("event_far", "Event FAR (/h)", "#D84315"),
        ("sample_specificity", "Sample Specificity", "#2E7D32"),
        ("auc", "AUC", "#6A1B9A"),
    ]
    for ax, (key, title, color) in zip(axes.flatten(), specs):
        values = [avg_by_budget[label][key] for label in labels]
        bars = ax.bar(labels, values, color=color, edgecolor="black", alpha=0.85)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{value:.3f}", ha="center", va="bottom", fontsize=9)
        ax.set_title(title)
        ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "01_overall_metrics.png"), dpi=150, bbox_inches="tight")
    plt.close()


def plot_budget_lines(records):
    gen_values = sorted({b["n_generations"] for b in BUDGETS})
    pop_values = sorted({b["pop_size"] for b in BUDGETS})

    def avg_metric(pop_size, metric):
        values = []
        for gen in gen_values:
            subset = [r for r in records if r["pop_size"] == pop_size and r["n_generations"] == gen]
            values.append(float(np.mean([r["metrics"][metric] for r in subset])))
        return values

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    fig.suptitle("Generation Count vs Metrics by Population Size", fontweight="bold")
    specs = [
        ("event_sensitivity", "Event Sensitivity"),
        ("event_far", "Event FAR (/h)"),
        ("sample_specificity", "Sample Specificity"),
        ("auc", "AUC"),
    ]
    for ax, (metric, title) in zip(axes.flatten(), specs):
        for pop_size, color in zip(pop_values, ["#1565C0", "#D84315"]):
            ax.plot(gen_values, avg_metric(pop_size, metric), "o-", lw=2, label=f"pop={pop_size}", color=color)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend()
    for ax in axes[-1]:
        ax.set_xlabel("n_generations")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "02_budget_lines.png"), dpi=150, bbox_inches="tight")
    plt.close()


def plot_patient_heatmaps(records):
    patients = RUN_PIDS
    labels = [b["label"] for b in BUDGETS]
    metric_specs = [
        ("event_sensitivity", "Event Sensitivity", "Blues"),
        ("event_far", "Event FAR (/h)", "Reds_r"),
        ("sample_specificity", "Sample Specificity", "Greens"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    fig.suptitle("Per-Patient Response to MOEA Budget", fontweight="bold")
    for ax, (metric, title, cmap) in zip(axes, metric_specs):
        heat = np.zeros((len(patients), len(labels)))
        for i, pid in enumerate(patients):
            for j, label in enumerate(labels):
                record = next(r for r in records if r["patient_id"] == pid and r["budget_label"] == label)
                heat[i, j] = record["metrics"][metric]
        im = ax.imshow(heat, cmap=cmap, aspect="auto", origin="lower")
        plt.colorbar(im, ax=ax)
        ax.set_title(title)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=30)
        ax.set_yticks(range(len(patients)))
        ax.set_yticklabels(patients)
        for i in range(len(patients)):
            for j in range(len(labels)):
                ax.text(j, i, f"{heat[i, j]:.2f}", ha="center", va="center", fontsize=8, color="black")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "03_patient_heatmaps.png"), dpi=150, bbox_inches="tight")
    plt.close()


def plot_runtime_and_pareto(records):
    labels = [b["label"] for b in BUDGETS]
    runtime = [float(np.mean([r["runtime_sec"] for r in records if r["budget_label"] == label])) for label in labels]
    pareto = [float(np.mean([r["pareto_size"] for r in records if r["budget_label"] == label])) for label in labels]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.suptitle("MOEA Budget Cost and Search Breadth", fontweight="bold")
    for ax, values, title, color in [
        (axes[0], runtime, "Runtime (s)", "#455A64"),
        (axes[1], pareto, "Pareto Front Size", "#00897B"),
    ]:
        bars = ax.bar(labels, values, color=color, edgecolor="black", alpha=0.85)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{value:.1f}", ha="center", va="bottom", fontsize=9)
        ax.set_title(title)
        ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "04_runtime_pareto.png"), dpi=150, bbox_inches="tight")
    plt.close()


def save_json(records, tuned_params):
    labels = [b["label"] for b in BUDGETS]
    summary = {}
    for label in labels:
        subset = [r for r in records if r["budget_label"] == label]
        summary[label] = {
            "pop_size": subset[0]["pop_size"],
            "n_generations": subset[0]["n_generations"],
            "avg_runtime_sec": float(np.mean([r["runtime_sec"] for r in subset])),
            "avg_pareto_size": float(np.mean([r["pareto_size"] for r in subset])),
            "avg_metrics": {
                key: float(np.mean([r["metrics"][key] for r in subset]))
                for key in ["event_sensitivity", "event_far", "sample_specificity", "comfort", "auc", "event_lead"]
            },
        }

    best_label = min(
        labels,
        key=lambda label: (
            max(0.0, summary[label]["avg_metrics"]["event_far"] - 3.0),
            -summary[label]["avg_metrics"]["event_sensitivity"],
            -summary[label]["avg_metrics"]["sample_specificity"],
        ),
    )
    payload = {
        "timestamp": datetime.now().isoformat(),
        "study": "moea_budget_main3_lowfar",
        "patients": RUN_PIDS,
        "fixed_postprocess_params": tuned_params,
        "budgets": BUDGETS,
        "best_budget_by_event_priority": best_label,
        "summary": summary,
        "records": records,
    }
    with open(os.path.join(OUTPUT_DIR, "results.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")


def main():
    with open(LOWFAR_JSON, "r", encoding="utf-8") as f:
        lowfar = json.load(f)
    tuned_params = {
        "clf_threshold": float(lowfar["clf_threshold"]),
        "fp_threshold": float(lowfar["fp_threshold"]),
        "fp_window": int(lowfar["fp_window"]),
    }

    print("=" * 60, flush=True)
    print(f"MOEA budget study on patients: {RUN_PIDS}", flush=True)
    print(f"Fixed low-FAR postprocess params: {tuned_params}", flush=True)
    print("=" * 60, flush=True)

    records = []
    for budget in BUDGETS:
        print(f"\n[Budget] {budget['label']} (pop={budget['pop_size']}, gen={budget['n_generations']})", flush=True)
        for pid in RUN_PIDS:
            print(f"  Running {pid} ...", flush=True)
            record = run_one(pid, budget, tuned_params)
            if record is None:
                print(f"    Skipped: {pid}", flush=True)
                continue
            metrics = record["metrics"]
            print(
                f"    EventSens={metrics['event_sensitivity']:.3f} FAR={metrics['event_far']:.3f} "
                f"Spec={metrics['sample_specificity']:.3f} AUC={metrics['auc']:.3f} "
                f"Runtime={record['runtime_sec']:.1f}s Pareto={record['pareto_size']}",
                flush=True,
            )
            records.append(record)

    save_json(records, tuned_params)
    plot_overall_metrics(records)
    plot_budget_lines(records)
    plot_patient_heatmaps(records)
    plot_runtime_and_pareto(records)
    print(f"\nAll outputs saved to: {OUTPUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
