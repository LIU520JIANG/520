#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run_exp5_patient_analysis.py

Experiment 5: patient-specific result analysis aligned with the main experiment
output stored in results/exp3_rf_reallead_main.

This script does not retrain models. It reads:
1. main experiment metrics from results.json
2. patient-specific phenotype details from interpretability/*_clinical_report.txt

It then produces:
- patient_analysis.json
- several cohort/patient-specific figures
- a text report for thesis writing
"""
import ast
import json
import os
from collections import Counter
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from seizure_config import BASE_DIR

MAIN_RESULT_DIR = os.path.join(BASE_DIR, "results", "exp3_rf_reallead_main")
MAIN_RESULT_JSON = os.path.join(MAIN_RESULT_DIR, "results.json")
INTERP_DIR = os.path.join(MAIN_RESULT_DIR, "interpretability")

OUTPUT_DIR = os.path.join(BASE_DIR, "results", "exp5_patient_analysis")
FIG_DIR = os.path.join(OUTPUT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)


FEATURE_GROUP_LABELS = {
    0: "Statistical",
    1: "NSD",
    2: "Spectral",
    3: "Wavelet",
    4: "Stat+NSD",
    5: "NSD+Spectral",
    6: "Spectral+Wavelet",
    7: "All",
}

FEATURE_GROUP_DIMS = {
    0: 4,
    1: 8,
    2: 10,
    3: 4,
    4: 12,
    5: 18,
    6: 14,
    7: 26,
}

LOBE_ORDER = ["frontal", "temporal", "central", "parietal", "occipital", "unknown"]
LOBE_COLORS = {
    "frontal": "#d65a5a",
    "temporal": "#4b8bbe",
    "central": "#3ca374",
    "parietal": "#d9a23c",
    "occipital": "#7b6fd0",
    "unknown": "#999999",
}

PRIMARY_METRICS = ["specificity", "comfort", "auc", "event_sensitivity", "event_far"]

PAPER_REFERENCES = {
    "core_idea": (
        "The paper optimizes seizure-prediction performance together with patient comfort, "
        "while automatically searching for patient-specific pre-ictal periods."
    ),
    "comfort_definition": (
        "Patient comfort is improved by using fewer electrodes and concentrating them in fewer lobes."
    ),
    "comfort_summary": (
        "The paper reports that 68/93 patients used three electrodes and 86/93 used two lobes in the modal solution."
    ),
    "performance_summary": (
        "The MOEA achieved above-chance performance for 32% of patients, which supports per-patient heterogeneity."
    ),
}


def _parse_literal(line, prefix):
    return ast.literal_eval(line.split(prefix, 1)[1].strip())


def _safe_ratio(num, den):
    return float(num) / float(den) if den else 0.0


def _minmax(values):
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return arr
    lo = float(np.min(arr))
    hi = float(np.max(arr))
    if hi <= lo:
        return np.full_like(arr, 0.5, dtype=float)
    return (arr - lo) / (hi - lo)


def load_main_results():
    if not os.path.exists(MAIN_RESULT_JSON):
        raise FileNotFoundError(f"Missing main result file: {MAIN_RESULT_JSON}")
    with open(MAIN_RESULT_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {item["patient_id"]: item for item in data.get("results", [])}


def parse_clinical_report(path):
    parsed = {}
    with open(path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("Patient: "):
                parsed["patient_id"] = line.split(": ", 1)[1]
            elif line.startswith("Selected leads: "):
                parsed["selected_leads"] = _parse_literal(line, "Selected leads: ")
            elif line.startswith("Unique leads: "):
                parsed["unique_leads"] = _parse_literal(line, "Unique leads: ")
            elif line.startswith("Dominant lobe: "):
                parsed["dominant_lobe"] = line.split(": ", 1)[1].strip().lower()
            elif line.startswith("Windows (s): "):
                parsed["window_lengths"] = _parse_literal(line, "Windows (s): ")
            elif line.startswith("Feature groups: "):
                parsed["feature_group_ids"] = _parse_literal(line, "Feature groups: ")
    required = ["patient_id", "selected_leads", "unique_leads", "dominant_lobe", "window_lengths", "feature_group_ids"]
    missing = [key for key in required if key not in parsed]
    if missing:
        raise ValueError(f"Report {path} is missing fields: {missing}")
    return parsed


def collect_patient_profiles():
    main_results = load_main_results()
    profiles = []

    for filename in sorted(os.listdir(INTERP_DIR)):
        if not filename.endswith("_clinical_report.txt"):
            continue
        report = parse_clinical_report(os.path.join(INTERP_DIR, filename))
        pid = report["patient_id"]
        if pid not in main_results:
            continue

        main_item = main_results[pid]
        metrics = dict(main_item.get("test_results", {}))
        lobe_counts = Counter()
        for lead in report["selected_leads"]:
            if "FP" in lead or lead.startswith("F"):
                lobe = "frontal"
            elif "T" in lead or "FT" in lead:
                lobe = "temporal"
            elif "CZ" in lead or "C" in lead:
                lobe = "central"
            elif "P" in lead:
                lobe = "parietal"
            elif "O" in lead:
                lobe = "occipital"
            else:
                lobe = "unknown"
            lobe_counts[lobe] += 1

        feature_group_labels = [
            FEATURE_GROUP_LABELS.get(idx, f"Group-{idx}")
            for idx in report["feature_group_ids"]
        ]
        feature_dims = sum(FEATURE_GROUP_DIMS.get(idx, 0) for idx in report["feature_group_ids"])
        feature_group_counter = Counter(feature_group_labels)

        profiles.append({
            "patient_id": pid,
            "params": main_item.get("params", {}),
            "validation_choice": main_item.get("validation_choice", {}),
            "test_results": metrics,
            "selected_leads": report["selected_leads"],
            "unique_leads": report["unique_leads"],
            "unique_lead_count": len(report["unique_leads"]),
            "dominant_lobe": report["dominant_lobe"],
            "occupied_lobes": sorted(lobe_counts.keys()),
            "occupied_lobe_count": len(lobe_counts),
            "dominant_lobe_ratio": _safe_ratio(max(lobe_counts.values()) if lobe_counts else 0, len(report["selected_leads"])),
            "lobe_counts": dict(lobe_counts),
            "window_lengths": report["window_lengths"],
            "window_mean": float(np.mean(report["window_lengths"])),
            "window_std": float(np.std(report["window_lengths"])),
            "feature_group_ids": report["feature_group_ids"],
            "feature_groups": feature_group_labels,
            "feature_group_counter": dict(feature_group_counter),
            "feature_dimension_total": int(feature_dims),
            "preictal_minutes": None,
            "has_preictal_from_main_output": False,
        })

    profiles.sort(key=lambda item: item["patient_id"])
    if not profiles:
        raise RuntimeError("No patient profiles could be reconstructed from the main experiment outputs.")
    return profiles


def attach_performance_labels(profiles):
    spec = [p["test_results"]["specificity"] for p in profiles]
    comfort = [p["test_results"]["comfort"] for p in profiles]
    auc = [p["test_results"]["auc"] for p in profiles]
    sens = [p["test_results"]["event_sensitivity"] for p in profiles]
    far = [p["test_results"]["event_far"] for p in profiles]

    spec_n = _minmax(spec)
    comfort_n = _minmax(comfort)
    auc_n = _minmax(auc)
    sens_n = _minmax(sens)
    far_n = 1.0 - _minmax(far)

    for idx, patient in enumerate(profiles):
        score = (
            0.30 * sens_n[idx]
            + 0.25 * auc_n[idx]
            + 0.20 * far_n[idx]
            + 0.15 * spec_n[idx]
            + 0.10 * comfort_n[idx]
        )
        patient["performance_score"] = float(score)
        patient["alerting_status"] = "detected" if patient["test_results"]["event_sensitivity"] > 0 else "missed"

    ordered = sorted(profiles, key=lambda item: item["performance_score"], reverse=True)
    split_idx = max(1, len(ordered) // 2)
    stronger_ids = {item["patient_id"] for item in ordered[:split_idx]}

    for patient in profiles:
        patient["performance_tier"] = "stronger" if patient["patient_id"] in stronger_ids else "weaker"

    return profiles


def save_analysis_json(profiles):
    payload = {
        "timestamp": datetime.now().isoformat(),
        "source_experiment": "exp3_rf_reallead_main",
        "paper_alignment": PAPER_REFERENCES,
        "patients": profiles,
        "limitations": [
            "Current main outputs do not persist the decoded pre-ictal period, so this script cannot reproduce the paper's pre-ictal mode analysis yet.",
            "Performance tiers are based on the available test metrics in this project, not on surrogate-validation statistics from the paper.",
        ],
    }
    output_path = os.path.join(OUTPUT_DIR, "patient_analysis.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return output_path


def plot_metric_heatmap(profiles):
    patients = [p["patient_id"] for p in profiles]
    metric_names = ["specificity", "comfort", "auc", "event_sensitivity", "event_far", "performance_score"]
    matrix = np.array([
        [
            p["test_results"]["specificity"],
            p["test_results"]["comfort"],
            p["test_results"]["auc"],
            p["test_results"]["event_sensitivity"],
            p["test_results"]["event_far"],
            p["performance_score"],
        ]
        for p in profiles
    ], dtype=float)

    display = matrix.copy()
    display[:, :-2] = _minmax(display[:, :-2].reshape(-1)).reshape(len(profiles), 4)
    display[:, 4] = 1.0 - _minmax(matrix[:, 4])
    display[:, 5] = _minmax(matrix[:, 5])

    fig, ax = plt.subplots(figsize=(10, 4.8))
    im = ax.imshow(display, aspect="auto", cmap="YlGnBu")
    ax.set_xticks(np.arange(len(metric_names)))
    ax.set_xticklabels(metric_names, rotation=20, ha="right")
    ax.set_yticks(np.arange(len(patients)))
    ax.set_yticklabels(patients)
    ax.set_title("Patient-Level Metric Heatmap", fontweight="bold")

    for i in range(len(patients)):
        for j in range(len(metric_names)):
            raw_value = matrix[i, j]
            text = f"{raw_value:.2f}" if j != 4 else f"{raw_value:.2f}/h"
            ax.text(j, i, text, ha="center", va="center", fontsize=9, color="black")

    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    plt.tight_layout()
    output_path = os.path.join(FIG_DIR, "01_patient_metric_heatmap.png")
    plt.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close()
    return output_path


def plot_configuration_summary(profiles):
    patients = [p["patient_id"] for p in profiles]
    unique_leads = [p["unique_lead_count"] for p in profiles]
    lobes = [p["occupied_lobe_count"] for p in profiles]
    win_std = [p["window_std"] for p in profiles]
    dims = [p["feature_dimension_total"] for p in profiles]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()
    series = [
        ("Unique leads", unique_leads, "#2f7ed8"),
        ("Occupied lobes", lobes, "#f28f43"),
        ("Window std (s)", win_std, "#5b9f50"),
        ("Feature dims", dims, "#8c62aa"),
    ]

    for ax, (title, values, color) in zip(axes, series):
        bars = ax.bar(patients, values, color=color, edgecolor="black", alpha=0.85)
        ax.set_title(title, fontweight="bold")
        ax.grid(True, axis="y", alpha=0.25)
        for bar, value in zip(bars, values):
            label = f"{value:.1f}" if isinstance(value, float) and abs(value - round(value)) > 1e-8 else f"{int(round(value))}"
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), label, ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    output_path = os.path.join(FIG_DIR, "02_configuration_summary.png")
    plt.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close()
    return output_path


def plot_lobe_distribution(profiles):
    patients = [p["patient_id"] for p in profiles]
    data = {lobe: [p["lobe_counts"].get(lobe, 0) for p in profiles] for lobe in LOBE_ORDER}

    fig, ax = plt.subplots(figsize=(11, 5.5))
    bottom = np.zeros(len(profiles))
    for lobe in LOBE_ORDER:
        vals = np.array(data[lobe], dtype=float)
        if not np.any(vals):
            continue
        ax.bar(
            patients,
            vals,
            bottom=bottom,
            label=lobe.capitalize(),
            color=LOBE_COLORS[lobe],
            edgecolor="black",
            alpha=0.9,
        )
        bottom += vals

    ax.set_ylabel("Selected hyper-features")
    ax.set_title("Lobe Concentration per Patient", fontweight="bold")
    ax.legend(ncol=3, fontsize=9)
    ax.grid(True, axis="y", alpha=0.25)
    plt.tight_layout()
    output_path = os.path.join(FIG_DIR, "03_lobe_distribution.png")
    plt.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close()
    return output_path


def plot_feature_group_usage(profiles):
    group_order = [FEATURE_GROUP_LABELS[idx] for idx in sorted(FEATURE_GROUP_LABELS)]
    matrix = np.array([
        [p["feature_group_counter"].get(group, 0) for group in group_order]
        for p in profiles
    ], dtype=float)

    fig, ax = plt.subplots(figsize=(12, 5))
    im = ax.imshow(matrix, aspect="auto", cmap="OrRd")
    ax.set_xticks(np.arange(len(group_order)))
    ax.set_xticklabels(group_order, rotation=35, ha="right")
    ax.set_yticks(np.arange(len(profiles)))
    ax.set_yticklabels([p["patient_id"] for p in profiles])
    ax.set_title("Feature Group Usage by Patient", fontweight="bold")

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = int(matrix[i, j])
            if value > 0:
                ax.text(j, i, str(value), ha="center", va="center", fontsize=9)

    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    plt.tight_layout()
    output_path = os.path.join(FIG_DIR, "04_feature_group_usage.png")
    plt.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close()
    return output_path


def plot_comfort_vs_performance(profiles):
    comfort = np.array([p["test_results"]["comfort"] for p in profiles], dtype=float)
    sensitivity = np.array([p["test_results"]["event_sensitivity"] for p in profiles], dtype=float)
    far = np.array([p["test_results"]["event_far"] for p in profiles], dtype=float)
    auc = np.array([p["test_results"]["auc"] for p in profiles], dtype=float)
    labels = [p["patient_id"] for p in profiles]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].scatter(comfort, sensitivity, s=90, color="#2f7ed8", edgecolor="black")
    for x, y, label in zip(comfort, sensitivity, labels):
        axes[0].text(x + 0.005, y + 0.01, label, fontsize=9)
    axes[0].set_xlabel("Comfort")
    axes[0].set_ylabel("Event sensitivity")
    axes[0].set_title("Comfort vs Event Sensitivity", fontweight="bold")
    axes[0].grid(True, alpha=0.25)

    sizes = 220 + 220 * _minmax(auc)
    axes[1].scatter(comfort, far, s=sizes, color="#f28f43", edgecolor="black", alpha=0.85)
    for x, y, label in zip(comfort, far, labels):
        axes[1].text(x + 0.005, y + 0.05, label, fontsize=9)
    axes[1].set_xlabel("Comfort")
    axes[1].set_ylabel("Event FAR (/h)")
    axes[1].set_title("Comfort vs False Alarm Burden", fontweight="bold")
    axes[1].grid(True, alpha=0.25)

    plt.tight_layout()
    output_path = os.path.join(FIG_DIR, "05_comfort_vs_performance.png")
    plt.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close()
    return output_path


def plot_tier_comparison(profiles):
    stronger = [p for p in profiles if p["performance_tier"] == "stronger"]
    weaker = [p for p in profiles if p["performance_tier"] == "weaker"]

    def avg(group, key):
        return float(np.mean([item[key] for item in group])) if group else 0.0

    metrics = [
        ("Unique leads", avg(stronger, "unique_lead_count"), avg(weaker, "unique_lead_count")),
        ("Occupied lobes", avg(stronger, "occupied_lobe_count"), avg(weaker, "occupied_lobe_count")),
        ("Window std", avg(stronger, "window_std"), avg(weaker, "window_std")),
        ("Comfort", float(np.mean([p["test_results"]["comfort"] for p in stronger])) if stronger else 0.0,
         float(np.mean([p["test_results"]["comfort"] for p in weaker])) if weaker else 0.0),
        ("Event sens.", float(np.mean([p["test_results"]["event_sensitivity"] for p in stronger])) if stronger else 0.0,
         float(np.mean([p["test_results"]["event_sensitivity"] for p in weaker])) if weaker else 0.0),
        ("Event FAR", float(np.mean([p["test_results"]["event_far"] for p in stronger])) if stronger else 0.0,
         float(np.mean([p["test_results"]["event_far"] for p in weaker])) if weaker else 0.0),
    ]

    labels = [item[0] for item in metrics]
    stronger_vals = [item[1] for item in metrics]
    weaker_vals = [item[2] for item in metrics]
    x = np.arange(len(labels))
    width = 0.38

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x - width / 2, stronger_vals, width, label="Stronger", color="#2d7f5e", edgecolor="black")
    ax.bar(x + width / 2, weaker_vals, width, label="Weaker", color="#c45c5c", edgecolor="black")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_title("Stronger vs Weaker Patient Profiles", fontweight="bold")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend()
    plt.tight_layout()
    output_path = os.path.join(FIG_DIR, "06_tier_comparison.png")
    plt.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close()
    return output_path


def write_report(profiles):
    mean_results = {
        metric: float(np.mean([p["test_results"][metric] for p in profiles]))
        for metric in PRIMARY_METRICS
    }
    lead_counts = [p["unique_lead_count"] for p in profiles]
    lobe_counts = [p["occupied_lobe_count"] for p in profiles]
    stronger = [p for p in profiles if p["performance_tier"] == "stronger"]
    weaker = [p for p in profiles if p["performance_tier"] == "weaker"]

    report_path = os.path.join(OUTPUT_DIR, "patient_analysis_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("=" * 78 + "\n")
        f.write("Patient-Specific Result Analysis (Aligned with exp3_rf_reallead_main)\n")
        f.write("=" * 78 + "\n\n")

        f.write("[1] Paper-aligned motivation\n")
        f.write(f"- {PAPER_REFERENCES['core_idea']}\n")
        f.write(f"- {PAPER_REFERENCES['comfort_definition']}\n")
        f.write(f"- {PAPER_REFERENCES['comfort_summary']}\n")
        f.write(f"- {PAPER_REFERENCES['performance_summary']}\n\n")

        f.write("[2] Cohort summary from the current main experiment\n")
        f.write(f"- Patients analysed: {[p['patient_id'] for p in profiles]}\n")
        f.write(f"- Mean specificity: {mean_results['specificity']:.4f}\n")
        f.write(f"- Mean comfort: {mean_results['comfort']:.4f}\n")
        f.write(f"- Mean AUC: {mean_results['auc']:.4f}\n")
        f.write(f"- Mean event sensitivity: {mean_results['event_sensitivity']:.4f}\n")
        f.write(f"- Mean event FAR: {mean_results['event_far']:.4f}/h\n")
        f.write(f"- Average unique leads per patient: {np.mean(lead_counts):.2f}\n")
        f.write(f"- Average occupied lobes per patient: {np.mean(lobe_counts):.2f}\n")
        f.write(f"- Patients with detected seizure events: {[p['patient_id'] for p in profiles if p['alerting_status'] == 'detected']}\n")
        f.write(f"- Patients with missed seizure events: {[p['patient_id'] for p in profiles if p['alerting_status'] == 'missed']}\n\n")

        f.write("[3] Stronger vs weaker patient groups\n")
        f.write(f"- Stronger tier: {[p['patient_id'] for p in stronger]}\n")
        f.write(f"- Weaker tier: {[p['patient_id'] for p in weaker]}\n")
        if stronger and weaker:
            f.write(f"- Stronger tier mean event sensitivity: {np.mean([p['test_results']['event_sensitivity'] for p in stronger]):.3f}\n")
            f.write(f"- Weaker tier mean event sensitivity: {np.mean([p['test_results']['event_sensitivity'] for p in weaker]):.3f}\n")
            f.write(f"- Stronger tier mean event FAR: {np.mean([p['test_results']['event_far'] for p in stronger]):.3f}/h\n")
            f.write(f"- Weaker tier mean event FAR: {np.mean([p['test_results']['event_far'] for p in weaker]):.3f}/h\n")
            f.write(f"- Stronger tier mean unique leads: {np.mean([p['unique_lead_count'] for p in stronger]):.2f}\n")
            f.write(f"- Weaker tier mean unique leads: {np.mean([p['unique_lead_count'] for p in weaker]):.2f}\n\n")
        else:
            f.write("- Group comparison is limited because one tier is empty.\n\n")

        f.write("[4] Per-patient phenotype notes\n")
        for patient in profiles:
            group_mode = Counter(patient["feature_groups"]).most_common(1)[0][0]
            f.write(f"- {patient['patient_id']}: tier={patient['performance_tier']}, ")
            f.write(
                f"spec={patient['test_results']['specificity']:.3f}, "
                f"auc={patient['test_results']['auc']:.3f}, "
                f"event_sens={patient['test_results']['event_sensitivity']:.3f}, "
                f"event_far={patient['test_results']['event_far']:.3f}/h, "
                f"comfort={patient['test_results']['comfort']:.3f}; "
            )
            f.write(
                f"unique_leads={patient['unique_leads']}, "
                f"dominant_lobe={patient['dominant_lobe']}, "
                f"window_mean={patient['window_mean']:.1f}s, "
                f"window_std={patient['window_std']:.1f}s, "
                f"top_feature_group={group_mode}\n"
            )

        f.write("\n[5] Current limitation\n")
        f.write("- The present main results keep post-hoc clinical reports, but they do not persist the decoded pre-ictal period.\n")
        f.write("- Therefore this analysis reproduces the paper's comfort/phenotype perspective, but not the pre-ictal mode histogram yet.\n")

    return report_path


def main():
    print("=" * 60)
    print("Exp5: Patient-Specific Analysis from Main Outputs")
    print("=" * 60)

    profiles = collect_patient_profiles()
    profiles = attach_performance_labels(profiles)

    json_path = save_analysis_json(profiles)
    report_path = write_report(profiles)

    generated = [
        plot_metric_heatmap(profiles),
        plot_configuration_summary(profiles),
        plot_lobe_distribution(profiles),
        plot_feature_group_usage(profiles),
        plot_comfort_vs_performance(profiles),
        plot_tier_comparison(profiles),
    ]

    print(f"[OK] Saved JSON: {json_path}")
    print(f"[OK] Saved report: {report_path}")
    for path in generated:
        print(f"[OK] Saved figure: {path}")


if __name__ == "__main__":
    main()
