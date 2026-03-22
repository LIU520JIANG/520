#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run_final_balanced.py
最终版实验入口：
  1. NSGA-II 选择超特征
  2. Random Forest 训练
  3. 在验证集上联合校准 clf_threshold / fp_window / 是否使用后处理
  4. 输出更平衡的 sensitivity / specificity

设计原则：
  - 样本级指标优先保证 sens/spec 的平衡，而不是单边追高
  - 某些患者后处理会明显降低灵敏度，因此允许自动切换为 no_post
  - 事件级指标中，若使用后处理，则 FAR 统计采用 refractory；否则直接统计
"""
import os
import json
import time
import warnings
from datetime import datetime

import numpy as np

warnings.filterwarnings("ignore")

from seizure_config import BASE_DIR, PATIENTS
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


OUTPUT_DIR = os.path.join(BASE_DIR, "results", "exp_final_balanced")
CACHE_DIR = os.path.join(BASE_DIR, "cache")
FIG_DIR = os.path.join(OUTPUT_DIR, "figures")
INTERP_DIR = os.path.join(OUTPUT_DIR, "interpretability")
TUNE_PARAMS = os.path.join(BASE_DIR, "results", "tune_params_5p", "best_params.json")
for d in [OUTPUT_DIR, CACHE_DIR, FIG_DIR, INTERP_DIR]:
    os.makedirs(d, exist_ok=True)

if os.path.exists(TUNE_PARAMS):
    with open(TUNE_PARAMS, "r", encoding="utf-8") as f:
        _tp = json.load(f)
    DEFAULT_CLF_THR = _tp.get("clf_threshold", 0.35)
    DEFAULT_FP_THR = _tp.get("fp_threshold", 0.323)
    DEFAULT_FP_WIN = _tp.get("fp_window", 2)
else:
    DEFAULT_CLF_THR, DEFAULT_FP_THR, DEFAULT_FP_WIN = 0.35, 0.323, 2

MIN_SPEC = 0.75
MIN_COMFORT = 0.40
MIN_SENS = 0.40
MAX_EVENT_FAR = 1.0
N_ESTIMATORS = 200
NSGA_POP = 40
NSGA_GEN = 20
RUN_PIDS = [p for p in PATIENTS[:6] if p != "chb02"][:5]
MAX_VALIDATED_INDIVIDUALS = 8


def _build_rf(y_train):
    weights = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
    cw = {int(c): w for c, w in zip(np.unique(y_train), weights)}
    return RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight=cw,
        random_state=42,
        n_jobs=1,
    )


def _compute_sample_metrics(pred, y_true):
    tp = np.sum((pred == 1) & (y_true == 1))
    fn = np.sum((pred == 0) & (y_true == 1))
    tn = np.sum((pred == 0) & (y_true == 0))
    fp = np.sum((pred == 1) & (y_true == 0))
    sens = tp / (tp + fn + 1e-10)
    spec = tn / (tn + fp + 1e-10)
    return float(sens), float(spec)


def _apply_mode(proba, clf_thr, fp_thr, fp_win, mode):
    if mode == "no_post":
        return (proba >= clf_thr).astype(int)
    pred_raw = (proba >= clf_thr).astype(float)
    return PostProcessor(threshold=fp_thr, window_size=fp_win).apply_firing_power(pred_raw)


def _compute_event_metrics_from_proba(rec_probas, rec_labels, cfg):
    pred_per_rec, labels_per_rec = [], []
    for proba, labels in zip(rec_probas, rec_labels):
        if cfg["mode"] == "post":
            pred_raw = (proba >= cfg["clf_threshold"]).astype(float)
            pred = PostProcessor(
                threshold=cfg["fp_threshold"],
                window_size=cfg["fp_window"],
            ).process(pred_raw)
        else:
            pred = (proba >= cfg["clf_threshold"]).astype(int)
        pred_per_rec.append(pred)
        labels_per_rec.append(labels)
    return compute_event_metrics(pred_per_rec, labels_per_rec)


def _candidate_sort_key(candidate):
    return (
        candidate["sensitivity"],
        -candidate["event_far"],
        candidate["specificity"],
        candidate["comfort"],
        candidate["event_lead"],
    )


def _constraint_violation(candidate):
    return (
        max(0.0, MIN_COMFORT - candidate["comfort"])
        + max(0.0, MIN_SENS - candidate["sensitivity"])
        + max(0.0, candidate["event_far"] - MAX_EVENT_FAR) / max(MAX_EVENT_FAR, 1e-9)
    )


def select_best_config_from_cv(cv_probas, cv_labels, comfort):
    best = None
    fallback = None
    clf_grid = np.arange(0.20, 0.81, 0.05)
    fp_win_grid = [1, 2, 3, 5]

    for clf_thr in clf_grid:
        for mode, fp_win_values in [("no_post", [1]), ("post", fp_win_grid)]:
            for fp_win in fp_win_values:
                fold_sens, fold_spec = [], []
                for proba, labels in zip(cv_probas, cv_labels):
                    pred = _apply_mode(proba, clf_thr, DEFAULT_FP_THR, fp_win, mode)
                    sens, spec = _compute_sample_metrics(pred, labels)
                    fold_sens.append(sens)
                    fold_spec.append(spec)

                candidate = {
                    "mode": mode,
                    "clf_threshold": float(clf_thr),
                    "fp_threshold": float(DEFAULT_FP_THR),
                    "fp_window": int(fp_win),
                    "sensitivity": float(np.mean(fold_sens)),
                    "specificity": float(np.mean(fold_spec)),
                    "comfort": float(comfort),
                }
                event_far, event_lead = _compute_event_metrics_from_proba(cv_probas, cv_labels, candidate)
                candidate["event_far"] = float(event_far)
                candidate["event_lead"] = float(event_lead)

                if (
                    fallback is None
                    or _constraint_violation(candidate) < _constraint_violation(fallback)
                    or (
                        abs(_constraint_violation(candidate) - _constraint_violation(fallback)) < 1e-12
                        and _candidate_sort_key(candidate) > _candidate_sort_key(fallback)
                    )
                ):
                    fallback = candidate

                if (
                    candidate["comfort"] >= MIN_COMFORT
                    and candidate["sensitivity"] >= MIN_SENS
                    and candidate["event_far"] <= MAX_EVENT_FAR
                ):
                    if best is None or _candidate_sort_key(candidate) > _candidate_sort_key(best):
                        best = candidate

    return best or fallback


def _fit_and_predict_record_proba(train_records, target_record, decoded):
    ev = BaseEvaluator(train_records, [target_record])
    X_tr, y_tr = ev.get_features(train_records, decoded)
    if len(X_tr) == 0 or np.unique(y_tr).size < 2:
        return None

    X_rec = None
    y_rec = None
    w_sec = _pick_window(decoded)
    for w in [w_sec, 30, 20, 40, 10]:
        if w in target_record["features"]:
            X_rec, y_rec = target_record["features"][w]
            X_rec = _select_features(X_rec, decoded)
            break
    if X_rec is None:
        return None

    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr)
    X_rec_s = sc.transform(X_rec)
    clf = _build_rf(y_tr)
    clf.fit(X_tr_s, y_tr)
    proba = clf.predict_proba(X_rec_s)[:, 1]
    return proba, y_rec


def _evaluate_individual_on_validation(individual, train_data, val_data):
    decoded = individual.decode()
    comfort = compute_comfort([hf["electrode"] for hf in decoded["hyper_features"]])

    train_val_records = list(train_data) + list(val_data)
    if len(train_val_records) < 3:
        return None

    cv_probas, cv_labels = [], []
    for i, held_out in enumerate(train_val_records):
        train_records = [r for j, r in enumerate(train_val_records) if j != i]
        result = _fit_and_predict_record_proba(train_records, held_out, decoded)
        if result is None:
            continue
        proba, labels = result
        cv_probas.append(proba)
        cv_labels.append(labels)

    if not cv_probas:
        return None

    best_cfg = select_best_config_from_cv(cv_probas, cv_labels, comfort)
    return {
        "individual": individual,
        "decoded": decoded,
        "calibration": best_cfg,
    }


def run_patient(pid):
    result = process_patient(pid, CACHE_DIR)
    if result is None:
        return None
    train_data, val_data, test_data, _ = result
    print(f"  Train:{len(train_data)} Val:{len(val_data)} Test:{len(test_data)}")

    evaluator = EvaluatorWithPost(train_data, val_data)
    optimizer = NSGA2Optimizer(pop_size=NSGA_POP, n_generations=NSGA_GEN)
    pareto, history = optimizer.evolve(evaluator.evaluate)

    valid = [ind for ind in pareto if not (ind.fitness[0] >= 0.99 and ind.fitness[1] >= 0.99)]
    if not valid:
        valid = pareto
    ranked = sorted(
        valid,
        key=lambda ind: (1 - ind.fitness[0]) * 0.45 + (1 - ind.fitness[1]) * 0.25 + (1 - ind.fitness[2]) * 0.30,
        reverse=True,
    )[:MAX_VALIDATED_INDIVIDUALS]
    validated = []
    for ind in ranked:
        item = _evaluate_individual_on_validation(ind, train_data, val_data)
        if item:
            validated.append(item)
    if not validated:
        return None

    constrained = [
        x for x in validated
        if (
            x["calibration"]["comfort"] >= MIN_COMFORT
            and x["calibration"]["sensitivity"] >= MIN_SENS
            and x["calibration"]["event_far"] <= MAX_EVENT_FAR
        )
    ]
    if constrained:
        validated = constrained
    best_item = max(validated, key=lambda x: _candidate_sort_key(x["calibration"]))
    best = best_item["individual"]
    decoded = best_item["decoded"]
    best_cfg = best_item["calibration"]
    print(
        "  [Calibration] "
        f"mode={best_cfg['mode']} clf_thr={best_cfg['clf_threshold']:.2f} "
        f"fp_win={best_cfg['fp_window']} sens={best_cfg['sensitivity']:.3f} "
        f"spec={best_cfg['specificity']:.3f} far={best_cfg['event_far']:.2f}/h "
        f"comfort={best_cfg['comfort']:.2f}"
    )

    ev = BaseEvaluator(train_data + val_data, test_data)
    X_tr, y_tr = ev.get_features(train_data + val_data, decoded)
    X_te, y_te = ev.get_features(test_data, decoded)
    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr)
    X_te_s = sc.transform(X_te)
    clf = _build_rf(y_tr)
    clf.fit(X_tr_s, y_tr)
    proba = clf.predict_proba(X_te_s)[:, 1]

    pred = _apply_mode(
        proba,
        best_cfg["clf_threshold"],
        best_cfg["fp_threshold"],
        best_cfg["fp_window"],
        best_cfg["mode"],
    )
    sens, spec = _compute_sample_metrics(pred, y_te)
    comf = compute_comfort([hf["electrode"] for hf in decoded["hyper_features"]])
    try:
        auc = roc_auc_score(y_te, proba)
    except Exception:
        auc = 0.5

    w_sec = _pick_window(decoded)
    pred_per_rec, labels_per_rec = [], []
    for rec in test_data:
        for w in [w_sec, 30, 20, 40, 10]:
            if w in rec["features"]:
                X_rec, y_rec = rec["features"][w]
                X_rec_s = sc.transform(_select_features(X_rec, decoded))
                p_rec = clf.predict_proba(X_rec_s)[:, 1]
                if best_cfg["mode"] == "post":
                    pred_raw_r = (p_rec >= best_cfg["clf_threshold"]).astype(float)
                    pred_r = PostProcessor(
                        threshold=best_cfg["fp_threshold"],
                        window_size=best_cfg["fp_window"],
                    ).process(pred_raw_r)
                else:
                    pred_r = (p_rec >= best_cfg["clf_threshold"]).astype(int)
                pred_per_rec.append(pred_r)
                labels_per_rec.append(y_rec)
                break
    event_far, event_lead = compute_event_metrics(pred_per_rec, labels_per_rec)

    test_results = {
        "sensitivity": sens,
        "specificity": spec,
        "comfort": comf,
        "auc": float(auc),
        "event_far": event_far,
        "event_lead": event_lead,
    }
    print(
        f"  Sens:{sens:.4f} Spec:{spec:.4f} Comf:{comf:.4f} "
        f"AUC:{auc:.4f} FAR:{event_far:.2f}/h Lead:{event_lead:.1f}min"
    )

    run_interpretability(pid, best, test_results, train_data + val_data, test_data, INTERP_DIR)
    return {
        "patient_id": pid,
        "history": history,
        "decoded": decoded,
        "calibration": best_cfg,
        "test_results": test_results,
    }


def main():
    print("=" * 60)
    print("Final Balanced Experiment: NSGA-II + RF + Adaptive Postprocess")
    print(
        f"  MIN_SPEC={MIN_SPEC} RF={N_ESTIMATORS} "
        f"NSGA(pop={NSGA_POP}, gen={NSGA_GEN})"
    )
    print("=" * 60)

    results = []
    for i, pid in enumerate(RUN_PIDS):
        print(f"\n[{i + 1}/{len(RUN_PIDS)}] {pid}")
        t0 = time.time()
        res = run_patient(pid)
        if res:
            results.append(res)
        print(f"  ({time.time() - t0:.1f}s)")

    if not results:
        print("No valid results.")
        return

    save_all(results, FIG_DIR, title_evo="Final Balanced Evolution", title_cmp="Final Balanced Results")
    plot_all_patients_topomap(results, INTERP_DIR)
    plot_all_patients_summary_table(results, INTERP_DIR)

    out = {
        "timestamp": datetime.now().isoformat(),
        "experiment": "final_balanced",
        "params": {
            "min_specificity": MIN_SPEC,
            "n_estimators": N_ESTIMATORS,
            "nsga_pop": NSGA_POP,
            "nsga_gen": NSGA_GEN,
            "default_fp_threshold": DEFAULT_FP_THR,
        },
        "results": [
            {
                "patient_id": r["patient_id"],
                "calibration": r["calibration"],
                "test_results": r["test_results"],
            }
            for r in results
        ],
    }
    with open(os.path.join(OUTPUT_DIR, "results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("\nMean results:")
    for metric in ["sensitivity", "specificity", "comfort", "auc", "event_far", "event_lead"]:
        vals = [r["test_results"][metric] for r in results]
        print(f"  {metric}: {np.mean(vals):.4f}")

    print(f"\n[OK] Results: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
