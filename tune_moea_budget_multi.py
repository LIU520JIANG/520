#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Tune MOEA budget under fixed low-FAR postprocess parameters.

Search methods:
- Grid Search
- Random Search
- Differential Evolution

Search space:
- pop_size
- n_generations

Evaluation:
- event_sensitivity
- event_far
- sample_specificity
- auc

Outputs:
- results/tune_moea_budget_multi_lowfar_main3/best_params.json
- results/tune_moea_budget_multi_lowfar_main3/*.png
"""
import itertools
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
from scipy.optimize import differential_evolution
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

OUTPUT_DIR = os.path.join(BASE_DIR, "results", "tune_moea_budget_multi_lowfar_main3")
CACHE_DIR = os.path.join(BASE_DIR, "cache")
LOWFAR_JSON = os.path.join(BASE_DIR, "results", "tune_params_event_lowfar_disjoint5", "best_params.json")
os.makedirs(OUTPUT_DIR, exist_ok=True)

RUN_PIDS = ["chb03", "chb05", "chb06"]
GRID_POP = [20, 30, 40]
GRID_GEN = [10, 20, 30]
N_RANDOM = 8
SEED = 42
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


def run_one_patient(pid, pop_size, n_generations, fixed_params):
    result = process_patient(pid, CACHE_DIR)
    if result is None:
        return None
    train_data, val_data, test_data, _ = result

    random.seed(SEED)
    np.random.seed(SEED)
    evaluator = EvaluatorWithPost(train_data, val_data)
    optimizer = NSGA2Optimizer(pop_size=int(pop_size), n_generations=int(n_generations))
    start = time.time()
    pareto, _ = optimizer.evolve(evaluator.evaluate)
    runtime = time.time() - start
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

    _, pred_per_rec, labels_per_rec = predict_records(
        clf,
        scaler,
        decoded,
        test_data,
        fixed_params["clf_threshold"],
        fixed_params["fp_threshold"],
        fixed_params["fp_window"],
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
        "event_sensitivity": float(event_sens),
        "event_far": float(event_far),
        "sample_specificity": sample_specificity(pred_flat, true_flat),
        "comfort": float(compute_comfort([hf["electrode"] for hf in decoded["hyper_features"]])),
        "auc": float(auc),
        "event_lead": float(event_lead),
        "runtime_sec": float(runtime),
        "pareto_size": int(len(pareto)),
    }


def score_result(avg_metrics):
    far_gap = max(0.0, avg_metrics["event_far"] - 3.0)
    return (
        -far_gap,
        -avg_metrics["event_far"],
        avg_metrics["event_sensitivity"],
        avg_metrics["sample_specificity"],
        avg_metrics["auc"],
    )


def evaluate_budget(pop_size, n_generations, fixed_params):
    patient_results = []
    for pid in RUN_PIDS:
        record = run_one_patient(pid, pop_size, n_generations, fixed_params)
        if record is not None:
            patient_results.append(record)

    avg_metrics = {
        key: float(np.mean([r[key] for r in patient_results]))
        for key in ["event_sensitivity", "event_far", "sample_specificity", "comfort", "auc", "event_lead", "runtime_sec", "pareto_size"]
    }
    return {
        "pop_size": int(pop_size),
        "n_generations": int(n_generations),
        "label": f"P{int(pop_size)}_G{int(n_generations)}",
        "avg_metrics": avg_metrics,
        "patient_results": patient_results,
    }


def run_grid_search(fixed_params):
    records = []
    start = time.time()
    for pop_size, n_generations in itertools.product(GRID_POP, GRID_GEN):
        records.append(evaluate_budget(pop_size, n_generations, fixed_params))
    best = max(records, key=lambda r: score_result(r["avg_metrics"]))
    return {"best": best, "records": records, "time": time.time() - start, "n_evals": len(records)}


def run_random_search(fixed_params):
    records = []
    curve = []
    best_score = None
    rng = np.random.default_rng(SEED)
    start = time.time()
    for _ in range(N_RANDOM):
        pop_size = int(rng.choice([20, 24, 28, 32, 36, 40]))
        n_generations = int(rng.choice([10, 12, 15, 18, 20, 24, 30]))
        record = evaluate_budget(pop_size, n_generations, fixed_params)
        records.append(record)
        current = score_result(record["avg_metrics"])
        if best_score is None or current > best_score:
            best_score = current
        curve.append(best_score[0] * -1 if best_score is not None else 0.0)
    best = max(records, key=lambda r: score_result(r["avg_metrics"]))
    return {"best": best, "records": records, "time": time.time() - start, "n_evals": len(records), "best_curve": curve}


def run_differential_evolution(fixed_params):
    history = []
    curve = []
    best_far_gap = None
    start = time.time()

    def objective(x):
        nonlocal best_far_gap
        pop_size = int(round(x[0] / 2.0) * 2)
        pop_size = min(max(pop_size, 20), 40)
        n_generations = int(round(x[1]))
        n_generations = min(max(n_generations, 10), 30)
        record = evaluate_budget(pop_size, n_generations, fixed_params)
        history.append(record)
        far_gap = max(0.0, record["avg_metrics"]["event_far"] - 3.0)
        if best_far_gap is None or far_gap < best_far_gap:
            best_far_gap = far_gap
        curve.append(best_far_gap if best_far_gap is not None else 0.0)
        s = score_result(record["avg_metrics"])
        return -(
            1000 * s[0] + 100 * s[1] + 10 * s[2] + s[3] + 0.1 * s[4]
        )

    differential_evolution(
        objective,
        [(20.0, 40.0), (10.0, 30.0)],
        maxiter=3,
        popsize=4,
        seed=SEED,
        tol=1e-3,
        polish=False,
    )
    best = max(history, key=lambda r: score_result(r["avg_metrics"]))
    return {"best": best, "records": history, "time": time.time() - start, "n_evals": len(history), "best_curve": curve}


def save_json(results_by_method, fixed_params):
    best_method = max(results_by_method, key=lambda m: score_result(results_by_method[m]["best"]["avg_metrics"]))
    best = results_by_method[best_method]["best"]
    payload = {
        "timestamp": datetime.now().isoformat(),
        "study": "tune_moea_budget_multi_lowfar_main3",
        "patients": RUN_PIDS,
        "fixed_postprocess_params": fixed_params,
        "best_method": best_method,
        "best_budget": {
            "pop_size": best["pop_size"],
            "n_generations": best["n_generations"],
            "label": best["label"],
            "avg_metrics": best["avg_metrics"],
        },
        "all_methods": {
            method: {
                "best_budget": data["best"]["label"],
                "pop_size": data["best"]["pop_size"],
                "n_generations": data["best"]["n_generations"],
                "avg_metrics": data["best"]["avg_metrics"],
                "n_evals": data["n_evals"],
                "time_sec": round(data["time"], 2),
            }
            for method, data in results_by_method.items()
        },
        "records": {
            method: data["records"] for method, data in results_by_method.items()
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
    fig.suptitle("Best MOEA Budget by Search Method", fontweight="bold")
    specs = [
        ("event_sensitivity", "Avg Event Sensitivity", "#1565C0"),
        ("event_far", "Avg Event FAR (/h)", "#D84315"),
        ("sample_specificity", "Avg Sample Specificity", "#2E7D32"),
    ]
    for ax, (key, title, color) in zip(axes, specs):
        values = [results_by_method[m]["best"]["avg_metrics"][key] for m in methods]
        bars = ax.bar(methods, values, color=color, edgecolor="black", alpha=0.85)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{value:.3f}", ha="center", va="bottom", fontsize=9)
        ax.set_title(title)
        ax.grid(True, alpha=0.3, axis="y")
        ax.tick_params(axis="x", labelrotation=15)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "01_method_comparison.png"), dpi=150, bbox_inches="tight")
    plt.close()


def plot_budget_space(records):
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(
        [r["avg_metrics"]["event_far"] for r in records],
        [r["avg_metrics"]["event_sensitivity"] for r in records],
        s=[20 + 4 * r["pop_size"] for r in records],
        c=[r["n_generations"] for r in records],
        cmap="viridis",
        alpha=0.75,
        edgecolors="black",
    )
    for r in records:
        ax.annotate(r["label"], (r["avg_metrics"]["event_far"], r["avg_metrics"]["event_sensitivity"]), textcoords="offset points", xytext=(4, 3), fontsize=8)
    ax.set_xlabel("Avg Event FAR (/h)")
    ax.set_ylabel("Avg Event Sensitivity")
    ax.set_title("MOEA Budget Search Space")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "02_budget_space.png"), dpi=150, bbox_inches="tight")
    plt.close()


def plot_heatmap(grid_records):
    pops = sorted({r["pop_size"] for r in grid_records})
    gens = sorted({r["n_generations"] for r in grid_records})
    metric_specs = [
        ("event_sensitivity", "Event Sensitivity", "Blues"),
        ("event_far", "Event FAR (/h)", "Reds_r"),
        ("sample_specificity", "Sample Specificity", "Greens"),
        ("auc", "AUC", "Purples"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    fig.suptitle("Grid Search Heatmaps for MOEA Budget", fontweight="bold")
    for ax, (metric, title, cmap) in zip(axes.flatten(), metric_specs):
        heat = np.zeros((len(pops), len(gens)))
        for i, pop_size in enumerate(pops):
            for j, n_generations in enumerate(gens):
                record = next(r for r in grid_records if r["pop_size"] == pop_size and r["n_generations"] == n_generations)
                heat[i, j] = record["avg_metrics"][metric]
        im = ax.imshow(heat, cmap=cmap, aspect="auto", origin="lower")
        plt.colorbar(im, ax=ax)
        ax.set_title(title)
        ax.set_xticks(range(len(gens)))
        ax.set_xticklabels(gens)
        ax.set_yticks(range(len(pops)))
        ax.set_yticklabels(pops)
        ax.set_xlabel("n_generations")
        ax.set_ylabel("pop_size")
        for i in range(len(pops)):
            for j in range(len(gens)):
                ax.text(j, i, f"{heat[i, j]:.2f}", ha="center", va="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "03_grid_heatmap.png"), dpi=150, bbox_inches="tight")
    plt.close()


def plot_per_patient(best):
    patient_results = best["patient_results"]
    patient_ids = [r["patient_id"] for r in patient_results]
    x = np.arange(len(patient_ids))
    width = 0.25
    fig, ax = plt.subplots(figsize=(10, 5))
    b1 = ax.bar(x - width, [r["event_sensitivity"] for r in patient_results], width, color="#1565C0", edgecolor="black", label="Event Sensitivity")
    b2 = ax.bar(x, [r["event_far"] for r in patient_results], width, color="#D84315", edgecolor="black", label="Event FAR (/h)")
    b3 = ax.bar(x + width, [r["sample_specificity"] for r in patient_results], width, color="#2E7D32", edgecolor="black", label="Sample Specificity")
    for bars in (b1, b2, b3):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(patient_ids)
    ax.set_title(f"Per-Patient Metrics Under Best MOEA Budget: {best['label']}")
    ax.grid(True, alpha=0.3, axis="y")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "04_best_per_patient.png"), dpi=150, bbox_inches="tight")
    plt.close()


def plot_efficiency(results_by_method):
    methods = list(results_by_method.keys())
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Search Efficiency for MOEA Budget Tuning", fontweight="bold")
    items = [
        ("n_evals", "Evaluations", "{:.0f}"),
        ("time", "Time (s)", "{:.1f}"),
        ("runtime_sec", "Best Avg Runtime (s)", "{:.1f}"),
    ]
    for ax, (key, title, fmt) in zip(axes, items):
        if key == "runtime_sec":
            values = [results_by_method[m]["best"]["avg_metrics"]["runtime_sec"] for m in methods]
        elif key == "time":
            values = [results_by_method[m]["time"] for m in methods]
        else:
            values = [results_by_method[m]["n_evals"] for m in methods]
        bars = ax.bar(methods, values, color=[METHOD_COLORS[m] for m in methods], edgecolor="black", alpha=0.85)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), fmt.format(value), ha="center", va="bottom", fontsize=9)
        ax.set_title(title)
        ax.grid(True, alpha=0.3, axis="y")
        ax.tick_params(axis="x", labelrotation=15)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "05_efficiency.png"), dpi=150, bbox_inches="tight")
    plt.close()


def main():
    with open(LOWFAR_JSON, "r", encoding="utf-8") as f:
        lowfar = json.load(f)
    fixed_params = {
        "clf_threshold": float(lowfar["clf_threshold"]),
        "fp_threshold": float(lowfar["fp_threshold"]),
        "fp_window": int(lowfar["fp_window"]),
    }

    print("=" * 60, flush=True)
    print(f"MOEA multi-method tuning on patients: {RUN_PIDS}", flush=True)
    print(f"Fixed low-FAR postprocess params: {fixed_params}", flush=True)
    print("=" * 60, flush=True)

    results_by_method = {}

    print("\n[Grid Search]", flush=True)
    results_by_method["Grid Search"] = run_grid_search(fixed_params)
    print(f"  Best: {results_by_method['Grid Search']['best']['label']} {results_by_method['Grid Search']['best']['avg_metrics']}", flush=True)

    print("\n[Random Search]", flush=True)
    results_by_method["Random Search"] = run_random_search(fixed_params)
    print(f"  Best: {results_by_method['Random Search']['best']['label']} {results_by_method['Random Search']['best']['avg_metrics']}", flush=True)

    print("\n[Differential Evolution]", flush=True)
    results_by_method["Differential Evolution"] = run_differential_evolution(fixed_params)
    print(f"  Best: {results_by_method['Differential Evolution']['best']['label']} {results_by_method['Differential Evolution']['best']['avg_metrics']}", flush=True)

    best_method, best, best_path = save_json(results_by_method, fixed_params)
    print("\n" + "=" * 60, flush=True)
    print(f"Best method: {best_method}", flush=True)
    print(f"Best MOEA budget: {best['label']} (pop={best['pop_size']}, gen={best['n_generations']})", flush=True)
    print(f"Saved best params: {best_path}", flush=True)
    print("=" * 60, flush=True)

    merged_records = []
    for data in results_by_method.values():
        merged_records.extend(data["records"])

    plot_method_comparison(results_by_method)
    plot_budget_space(merged_records)
    plot_heatmap(results_by_method["Grid Search"]["records"])
    plot_per_patient(best)
    plot_efficiency(results_by_method)
    print(f"All outputs saved to: {OUTPUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
