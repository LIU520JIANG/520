#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
interpretability.py

Interpretability utilities for the real bipolar-lead pipeline.
"""
import os
import re
import warnings
from collections import Counter

import numpy as np

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.image as mpimg
from matplotlib.patches import Circle

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_class_weight

from seizure_config import ELECTRODE_LOBES, STANDARD_ELECTRODES
from evaluator import BaseEvaluator


BASE_ELECTRODE_POS_2D = {
    "FP1": (-0.18, 0.85), "FP2": (0.18, 0.85),
    "F7": (-0.65, 0.54), "F3": (-0.33, 0.60), "FZ": (0.00, 0.65), "F4": (0.33, 0.60), "F8": (0.65, 0.54),
    "T7": (-0.85, 0.00), "C3": (-0.45, 0.00), "CZ": (0.00, 0.00), "C4": (0.45, 0.00), "T8": (0.85, 0.00),
    "P7": (-0.65, -0.54), "P3": (-0.33, -0.60), "PZ": (0.00, -0.65), "P4": (0.33, -0.60), "P8": (0.65, -0.54),
    "O1": (-0.18, -0.88), "O2": (0.18, -0.88),
    "FT9": (-0.90, 0.30), "FT10": (0.90, 0.30),
}

LOBE_COLORS = {
    "frontal": "#FF6B6B",
    "central": "#4ECDC4",
    "temporal": "#45B7D1",
    "parietal": "#96CEB4",
    "occipital": "#FFEAA7",
    "unknown": "#DDA0DD",
}


def _lead_anchor(name):
    if name in BASE_ELECTRODE_POS_2D:
        return BASE_ELECTRODE_POS_2D[name]
    if "-" in name:
        left, right = name.split("-", 1)
        if left in BASE_ELECTRODE_POS_2D and right in BASE_ELECTRODE_POS_2D:
            x1, y1 = BASE_ELECTRODE_POS_2D[left]
            x2, y2 = BASE_ELECTRODE_POS_2D[right]
            return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
    return None


LEAD_POS_2D = {
    lead: pos for lead in STANDARD_ELECTRODES
    if (pos := _lead_anchor(lead)) is not None
}


FEATURE_NAMES = []
for lead in STANDARD_ELECTRODES:
    FEATURE_NAMES.extend([f"Stat_{lead}_{s}" for s in ["mean", "std", "skew", "kurt"]])
    FEATURE_NAMES.extend([f"NSD_{lead}_band{b}" for b in range(8)])
    FEATURE_NAMES.extend([f"Spec_{lead}_{s}" for s in ["centroid", "bandwidth", "d", "t", "a", "b", "lg", "mg", "hg", "broad"]])
    FEATURE_NAMES.extend([f"Wav_{lead}_lvl{l}" for l in range(4)])


def _draw_head(ax):
    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-1.25, 1.25)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(Circle((0, 0), 1.0, fill=False, edgecolor="black", linewidth=2.5))
    ax.plot([-.05, 0, .05], [0.98, 1.12, 0.98], "k-", lw=2)
    for sign in [-1, 1]:
        ax.plot([sign * 0.98, sign * 1.08, sign * 1.10, sign * 1.08, sign * 0.98],
                [0.12, 0.10, 0.00, -0.10, -0.12], "k-", lw=2)


def plot_feature_importance(clf, feature_dim, output_path, patient_id, top_n=20):
    importances = clf.feature_importances_
    n = min(len(importances), len(FEATURE_NAMES))
    idx = np.argsort(importances[:n])[::-1][:top_n]
    names = [FEATURE_NAMES[i] for i in idx]
    vals = importances[idx]

    colors = []
    for name in names:
        if name.startswith("Stat_"):
            colors.append("#2196F3")
        elif name.startswith("NSD_"):
            colors.append("#4CAF50")
        elif name.startswith("Spec_"):
            colors.append("#FF9800")
        else:
            colors.append("#9C27B0")

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.barh(range(len(idx)), vals[::-1], color=colors[::-1], edgecolor="black", alpha=0.85)
    ax.set_yticks(range(len(idx)))
    ax.set_yticklabels(names[::-1], fontsize=8)
    ax.set_xlabel("Feature Importance")
    ax.set_title(f"Patient {patient_id} Top Feature Importance", fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.3, axis="x")
    plt.tight_layout()
    path = os.path.join(output_path, f"{patient_id}_feature_importance.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Interp] Saved: {path}")
    return path


def plot_shap_values(clf, X_test, output_path, patient_id, top_n=15):
    if not HAS_SHAP:
        print("  [Interp] shap not installed, skipping SHAP plot")
        return None

    explainer = shap.TreeExplainer(clf)
    shap_values = explainer.shap_values(X_test)
    sv = shap_values[1] if isinstance(shap_values, list) else shap_values
    mean_abs = np.mean(np.abs(sv), axis=0)
    n = min(len(mean_abs), len(FEATURE_NAMES))
    idx = np.argsort(mean_abs[:n])[::-1][:top_n]

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(range(len(idx)), mean_abs[idx][::-1], color="#E91E63", edgecolor="black", alpha=0.8)
    ax.set_yticks(range(len(idx)))
    ax.set_yticklabels([FEATURE_NAMES[i] for i in idx][::-1], fontsize=8)
    ax.set_xlabel("Mean |SHAP|")
    ax.set_title(f"Patient {patient_id} SHAP Summary", fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.3, axis="x")
    plt.tight_layout()
    path = os.path.join(output_path, f"{patient_id}_shap.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Interp] Saved: {path}")
    return path


def plot_electrode_topomap(selected_electrodes, output_path, patient_id, importance_dict=None):
    fig, ax = plt.subplots(figsize=(8, 8))
    _draw_head(ax)

    for lead, (x, y) in LEAD_POS_2D.items():
        ax.plot(x, y, "o", color="#D9D9D9", markersize=8, zorder=2)
        ax.text(x, y + 0.05, lead, ha="center", va="bottom", fontsize=6, color="#777777")

    for lead in selected_electrodes:
        if lead not in LEAD_POS_2D:
            continue
        x, y = LEAD_POS_2D[lead]
        lobe = ELECTRODE_LOBES.get(lead, "unknown")
        color = LOBE_COLORS.get(lobe, "#DDA0DD")
        size = 18
        if importance_dict and lead in importance_dict:
            size = 12 + importance_dict[lead] * 28
        ax.plot(x, y, "o", color=color, markersize=size, markeredgecolor="black", markeredgewidth=1.5, zorder=3)
        ax.text(x, y, lead, ha="center", va="center", fontsize=6.5, color="white", fontweight="bold", zorder=4)

    used_lobes = {ELECTRODE_LOBES.get(e, "unknown") for e in selected_electrodes}
    legend = [mpatches.Patch(color=LOBE_COLORS[l], label=l.capitalize()) for l in used_lobes if l in LOBE_COLORS]
    if legend:
        ax.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.5, -0.08), ncol=3, fontsize=9)

    unique_leads = len(set(selected_electrodes))
    ax.set_title(
        f"Patient {patient_id} Selected Bipolar Leads\n"
        f"({unique_leads} unique leads, labels shown at lead midpoint)",
        fontsize=12,
        fontweight="bold",
        pad=15,
    )
    plt.tight_layout()
    path = os.path.join(output_path, f"{patient_id}_topomap.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Interp] Saved: {path}")
    return path


def generate_clinical_report(patient_id, best_individual, test_results, clf, output_path):
    decoded = best_individual.decode()
    hfs = decoded["hyper_features"]
    leads = [hf["electrode"] for hf in hfs]
    lobes = [ELECTRODE_LOBES.get(lead, "unknown") for lead in leads]
    windows = [hf["window_length"] for hf in hfs]
    groups = [hf["feature_group"] for hf in hfs]
    dom_lobe = Counter(lobes).most_common(1)[0][0]

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle(f"Patient {patient_id} Interpretability Report", fontsize=14, fontweight="bold")

    ax = axes[0]
    ax.axis("off")
    table_data = [["HF", "Lead", "Window(s)", "Group", "Lobe"]]
    for i, hf in enumerate(hfs, start=1):
        table_data.append([
            f"HF-{i}",
            hf["electrode"],
            str(hf["window_length"]),
            str(hf["feature_group"]),
            ELECTRODE_LOBES.get(hf["electrode"], "unknown").capitalize(),
        ])
    tbl = ax.table(cellText=table_data, cellLoc="center", loc="center", colWidths=[0.12, 0.28, 0.14, 0.16, 0.18])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 1.8)

    ax2 = axes[1]
    lobe_counts = Counter(lobes)
    ax2.pie(
        list(lobe_counts.values()),
        labels=[k.capitalize() for k in lobe_counts.keys()],
        colors=[LOBE_COLORS.get(k, "#DDA0DD") for k in lobe_counts.keys()],
        autopct="%1.0f%%",
        startangle=90,
        textprops={"fontsize": 9},
    )
    ax2.set_title("Lead distribution by lobe", fontsize=11, fontweight="bold")

    png_path = os.path.join(output_path, f"{patient_id}_clinical_report.png")
    plt.tight_layout()
    plt.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Interp] Saved: {png_path}")

    text_lines = [
        f"Patient: {patient_id}",
        f"Selected leads: {leads}",
        f"Unique leads: {list(dict.fromkeys(leads))}",
        f"Dominant lobe: {dom_lobe}",
        f"Windows (s): {windows}",
        f"Feature groups: {groups}",
        "",
        "Text interpretation:",
        f"- This patient-specific solution retained {len(set(leads))} unique bipolar leads.",
        f"- The dominant lobe is {dom_lobe}, suggesting the selected solution concentrates on that region.",
        "- Labels in the topomap are drawn at the midpoint of each bipolar lead, not at a single 10-20 electrode.",
        "",
        "Primary metrics:",
        f"- Specificity: {test_results.get('specificity', 0):.4f}",
        f"- Comfort: {test_results.get('comfort', 0):.4f}",
        f"- AUC: {test_results.get('auc', 0):.4f}",
        f"- Event sensitivity: {test_results.get('event_sensitivity', 0):.4f}",
        f"- Event FAR (/h): {test_results.get('event_far', 0):.4f}",
    ]
    text_path = os.path.join(output_path, f"{patient_id}_clinical_report.txt")
    with open(text_path, "w", encoding="utf-8") as f:
        f.write("\n".join(text_lines))
    print(f"  [Interp] Saved: {text_path}")
    return png_path, text_path


def plot_all_patients_topomap(results_list, output_path):
    import math

    n = len(results_list)
    n_rows = 2
    n_cols = math.ceil(n / n_rows)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.5 * n_cols, 7 * n_rows))
    axes = np.atleast_1d(axes).flatten()

    for ax in axes[n:]:
        ax.set_visible(False)

    for ax, r in zip(axes[:n], results_list):
        _draw_head(ax)
        pid = r["patient_id"]
        leads = [hf["electrode"] for hf in r["decoded"]["hyper_features"]]
        counter = Counter(leads)

        for lead, (x, y) in LEAD_POS_2D.items():
            ax.plot(x, y, "o", color="#EEEEEE", markersize=6, zorder=2)
            ax.text(x, y + 0.06, lead, ha="center", va="bottom", fontsize=5, color="#999999")

        for lead, cnt in counter.items():
            if lead not in LEAD_POS_2D:
                continue
            x, y = LEAD_POS_2D[lead]
            lobe = ELECTRODE_LOBES.get(lead, "unknown")
            color = LOBE_COLORS.get(lobe, "#DDA0DD")
            size = 10 + cnt * 5
            ax.plot(x, y, "o", color=color, markersize=size, markeredgecolor="black", markeredgewidth=1.5, zorder=3)
            ax.text(x, y, lead, ha="center", va="center", fontsize=5.5, color="white", fontweight="bold", zorder=4)

        tr = r["test_results"]
        ax.set_title(
            f"{pid}\nSpec={tr['specificity']:.2f} Comfort={tr['comfort']:.2f} AUC={tr['auc']:.2f}\n"
            f"EventSens={tr['event_sensitivity']:.2f} FAR={tr['event_far']:.2f}/h",
            fontsize=10,
            fontweight="bold",
            pad=8,
        )

    legend = [mpatches.Patch(color=color, label=lobe.capitalize()) for lobe, color in LOBE_COLORS.items()]
    fig.legend(handles=legend, loc="lower center", ncol=len(LOBE_COLORS), fontsize=9, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("All Patients Selected Bipolar Leads", fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0.07, 1, 0.98])
    path = os.path.join(output_path, "all_patients_topomap.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Interp] Saved: {path}")
    return path


def plot_all_patients_summary_table(results_list, output_path):
    columns = ["Patient", "Dom.Lobe", "Leads", "Specificity", "Comfort", "AUC", "Event Sens.", "Event FAR(/h)"]
    rows = []
    for r in results_list:
        decoded = r["decoded"]
        leads = [hf["electrode"] for hf in decoded["hyper_features"]]
        dom = r.get("dominant_lobe")
        if dom:
            dom = str(dom).capitalize()
        else:
            dom = Counter([ELECTRODE_LOBES.get(lead, "?") for lead in leads]).most_common(1)[0][0].capitalize()
        tr = r["test_results"]
        rows.append([
            r["patient_id"],
            dom,
            ", ".join(list(dict.fromkeys(leads))),
            f"{tr.get('specificity', 0):.3f}",
            f"{tr.get('comfort', 0):.3f}",
            f"{tr.get('auc', 0):.3f}",
            f"{tr.get('event_sensitivity', 0):.3f}",
            f"{tr.get('event_far', 0):.2f}",
        ])

    def _mean(key):
        return np.mean([r["test_results"].get(key, 0) for r in results_list])

    rows.append([
        "Mean",
        "-",
        "-",
        f"{_mean('specificity'):.3f}",
        f"{_mean('comfort'):.3f}",
        f"{_mean('auc'):.3f}",
        f"{_mean('event_sensitivity'):.3f}",
        f"{_mean('event_far'):.2f}",
    ])

    fig, ax = plt.subplots(figsize=(22, max(3, len(rows) * 0.7 + 2)))
    ax.axis("off")
    tbl = ax.table(
        cellText=rows,
        colLabels=columns,
        cellLoc="center",
        loc="center",
        colWidths=[0.08, 0.08, 0.30, 0.09, 0.09, 0.08, 0.09, 0.10],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 2.2)

    for j in range(len(columns)):
        tbl[(0, j)].set_facecolor("#1565C0")
        tbl[(0, j)].set_text_props(weight="bold", color="white")
        tbl[(len(rows), j)].set_facecolor("#BBDEFB")
        tbl[(len(rows), j)].set_text_props(weight="bold")

    ax.set_title("All Patients Performance Summary", fontsize=13, fontweight="bold", pad=20)
    plt.tight_layout()
    path = os.path.join(output_path, "all_patients_summary_table.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Interp] Saved: {path}")
    return path


def rebuild_summary_table_from_reports(output_path):
    report_files = sorted(
        f for f in os.listdir(output_path)
        if f.endswith("_clinical_report.txt")
    )
    if not report_files:
        raise FileNotFoundError(f"No clinical report text files found in: {output_path}")

    metric_patterns = {
        "specificity": re.compile(r"^- Specificity:\s*([0-9.]+)\s*$"),
        "comfort": re.compile(r"^- Comfort:\s*([0-9.]+)\s*$"),
        "auc": re.compile(r"^- AUC:\s*([0-9.]+)\s*$"),
        "event_sensitivity": re.compile(r"^- Event sensitivity:\s*([0-9.]+)\s*$"),
        "event_far": re.compile(r"^- Event FAR \(/h\):\s*([0-9.]+)\s*$"),
    }

    results_list = []
    for filename in report_files:
        path = os.path.join(output_path, filename)
        with open(path, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f]

        data = {
            "patient_id": None,
            "dominant_lobe": None,
            "decoded": {"hyper_features": []},
            "test_results": {},
        }

        for line in lines:
            if line.startswith("Patient: "):
                data["patient_id"] = line.split(":", 1)[1].strip()
            elif line.startswith("Dominant lobe: "):
                data["dominant_lobe"] = line.split(":", 1)[1].strip()
            elif line.startswith("Unique leads: "):
                leads_text = line.split(":", 1)[1].strip()
                leads = re.findall(r"'([^']+)'", leads_text)
                data["decoded"]["hyper_features"] = [{"electrode": lead} for lead in leads]
            else:
                for key, pattern in metric_patterns.items():
                    match = pattern.match(line)
                    if match:
                        data["test_results"][key] = float(match.group(1))
                        break

        if not data["patient_id"]:
            continue
        if not data["decoded"]["hyper_features"]:
            raise ValueError(f"Missing unique leads in report: {path}")
        for key in metric_patterns:
            if key not in data["test_results"]:
                raise ValueError(f"Missing metric '{key}' in report: {path}")
        results_list.append(data)

    return plot_all_patients_summary_table(results_list, output_path)


def _load_results_from_reports(output_path):
    report_files = sorted(
        f for f in os.listdir(output_path)
        if f.endswith("_clinical_report.txt")
    )
    if not report_files:
        raise FileNotFoundError(f"No clinical report text files found in: {output_path}")

    metric_patterns = {
        "specificity": re.compile(r"^- Specificity:\s*([0-9.]+)\s*$"),
        "comfort": re.compile(r"^- Comfort:\s*([0-9.]+)\s*$"),
        "auc": re.compile(r"^- AUC:\s*([0-9.]+)\s*$"),
        "event_sensitivity": re.compile(r"^- Event sensitivity:\s*([0-9.]+)\s*$"),
        "event_far": re.compile(r"^- Event FAR \(/h\):\s*([0-9.]+)\s*$"),
    }

    results_list = []
    for filename in report_files:
        path = os.path.join(output_path, filename)
        with open(path, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f]

        data = {
            "patient_id": None,
            "dominant_lobe": None,
            "decoded": {"hyper_features": []},
            "test_results": {},
        }

        for line in lines:
            if line.startswith("Patient: "):
                data["patient_id"] = line.split(":", 1)[1].strip()
            elif line.startswith("Dominant lobe: "):
                data["dominant_lobe"] = line.split(":", 1)[1].strip()
            elif line.startswith("Unique leads: "):
                leads_text = line.split(":", 1)[1].strip()
                leads = re.findall(r"'([^']+)'", leads_text)
                data["decoded"]["hyper_features"] = [{"electrode": lead} for lead in leads]
            else:
                for key, pattern in metric_patterns.items():
                    match = pattern.match(line)
                    if match:
                        data["test_results"][key] = float(match.group(1))
                        break

        if not data["patient_id"]:
            continue
        if not data["decoded"]["hyper_features"]:
            raise ValueError(f"Missing unique leads in report: {path}")
        for key in metric_patterns:
            if key not in data["test_results"]:
                raise ValueError(f"Missing metric '{key}' in report: {path}")
        results_list.append(data)

    return results_list


def sanitize_report_texts(output_path):
    report_files = [
        f for f in os.listdir(output_path)
        if f.endswith("_clinical_report.txt")
    ]
    for filename in report_files:
        path = os.path.join(output_path, filename)
        with open(path, "r", encoding="utf-8") as f:
            lines = [line.rstrip("\n") for line in f]
        cleaned = [line for line in lines if not line.startswith("- Lead time (min):")]
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(cleaned).rstrip() + "\n")


def rebuild_topomap_from_reports(output_path):
    results_list = _load_results_from_reports(output_path)
    return plot_all_patients_topomap(results_list, output_path)


def _metric_box_lines(test_results):
    return [
        f"Specificity: {test_results['specificity']:.3f}",
        f"Comfort: {test_results['comfort']:.3f}",
        f"AUC: {test_results['auc']:.3f}",
        f"Event Sens.: {test_results['event_sensitivity']:.3f}",
        f"Event FAR(/h): {test_results['event_far']:.2f}",
    ]


def annotate_patient_images_from_reports(output_path):
    results_list = _load_results_from_reports(output_path)
    for r in results_list:
        pid = r["patient_id"]
        metric_text = "\n".join(_metric_box_lines(r["test_results"]))
        image_names = [
            f"{pid}_topomap.png",
            f"{pid}_feature_importance.png",
            f"{pid}_clinical_report.png",
        ]
        for image_name in image_names:
            path = os.path.join(output_path, image_name)
            if not os.path.exists(path):
                continue
            img = mpimg.imread(path)
            height, width = img.shape[:2]
            fig_w = max(8, width / 150.0)
            fig_h = max(6, height / 150.0)
            fig, ax = plt.subplots(figsize=(fig_w, fig_h))
            ax.imshow(img)
            ax.axis("off")
            ax.text(
                0.985,
                0.97,
                metric_text,
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=10,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#1565C0", alpha=0.92),
            )
            plt.tight_layout(pad=0)
            plt.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0)
            plt.close()
            print(f"  [Interp] Annotated: {path}")


def refresh_interpretability_from_reports(output_path):
    sanitize_report_texts(output_path)
    rebuild_summary_table_from_reports(output_path)
    rebuild_topomap_from_reports(output_path)
    annotate_patient_images_from_reports(output_path)


def run_interpretability(patient_id, best_individual, test_results, train_data, test_data, output_path):
    os.makedirs(output_path, exist_ok=True)
    decoded = best_individual.decode()

    ev = BaseEvaluator(train_data, test_data)
    X_tr, y_tr = ev.get_features(train_data, decoded)
    X_te, y_te = ev.get_features(test_data, decoded)
    if len(X_tr) == 0 or len(X_te) == 0:
        return

    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr)
    X_te_s = sc.transform(X_te)

    weights = compute_class_weight("balanced", classes=np.unique(y_tr), y=y_tr)
    cw = {int(c): w for c, w in zip(np.unique(y_tr), weights)}
    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight=cw,
        random_state=42,
        n_jobs=1,
    )
    clf.fit(X_tr_s, y_tr)

    plot_feature_importance(clf, X_tr_s.shape[1], output_path, patient_id)
    if HAS_SHAP and len(X_te_s) > 0:
        plot_shap_values(clf, X_te_s[:min(50, len(X_te_s))], output_path, patient_id)

    selected_electrodes = [hf["electrode"] for hf in decoded["hyper_features"]]
    importances = clf.feature_importances_
    n_sel = max(1, len(selected_electrodes))
    chunk = max(1, len(importances) // n_sel)
    lead_scores = {}
    for i, lead in enumerate(selected_electrodes):
        seg = importances[i * chunk:(i + 1) * chunk]
        lead_scores[lead] = float(np.mean(seg)) if len(seg) > 0 else 0.0
    if lead_scores:
        max_val = max(lead_scores.values()) + 1e-10
        lead_scores = {k: v / max_val for k, v in lead_scores.items()}

    plot_electrode_topomap(selected_electrodes, output_path, patient_id, importance_dict=lead_scores)
    generate_clinical_report(patient_id, best_individual, test_results, clf, output_path)
