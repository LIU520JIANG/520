#!/usr/bin/env python
# -*- coding: utf-8 -*-
import os

import matplotlib.pyplot as plt


BASE_DIR = r"C:\Program Files\project\liu\02-我的代码\模块化实验代码"
OUTPUT_PATH = os.path.join(BASE_DIR, "final_optimization_roadmap.png")


def add_table(ax, title, columns, rows, bbox):
    ax.text(
        bbox[0],
        bbox[1] + bbox[3] + 0.02,
        title,
        fontsize=15,
        fontweight="bold",
        ha="left",
        va="bottom",
        transform=ax.transAxes,
    )
    table = ax.table(
        cellText=rows,
        colLabels=columns,
        cellLoc="left",
        colLoc="left",
        bbox=bbox,
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#666666")
        cell.set_linewidth(0.8)
        if row == 0:
            cell.set_facecolor("#DCEAF7")
            cell.set_text_props(weight="bold")
        else:
            cell.set_facecolor("#FAFAFA" if row % 2 == 0 else "#F1F6FB")
    return table


def main():
    fig = plt.figure(figsize=(20, 12), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")

    fig.text(
        0.03,
        0.965,
        "Final-Stage Optimization Roadmap",
        fontsize=22,
        fontweight="bold",
        ha="left",
        va="top",
    )
    fig.text(
        0.03,
        0.935,
        "Focus on balancing event sensitivity and false alarms, while stabilizing patient-level performance.",
        fontsize=12,
        ha="left",
        va="top",
        color="#444444",
    )

    roadmap_columns = ["Priority", "Goal", "Why", "Actions", "Expected Gain"]
    roadmap_rows = [
        ["1", "Balance event_sensitivity and event_far", "Core task outcome", "Tune clf_threshold / fp_threshold / fp_window under the fixed main pipeline", "Higher detection with lower false alarms"],
        ["2", "Improve hard patients", "Current patient gap is large", "Analyze chb01 / chb04 / chb06 separately with patient-specific settings", "More stable cross-patient performance"],
        ["3", "Jointly tune postprocess and MOEA budget", "Both affect final metrics", "Compare pop_size / generations together with postprocess settings", "Find a steadier operating point"],
        ["4", "Refine leads and feature groups", "Weak representations limit upper bound", "Relax lead search for hard cases and run feature-group ablations", "Better AUC and event metrics"],
        ["5", "Unify reporting protocol", "Clearer defense narrative", "Use event metrics in the main table; keep sample metrics in the supplement", "More defensible conclusions"],
        ["6", "Add failure-case analysis", "Need to explain misses and false alarms", "Keep typical success and failure cases for interpretation", "Stronger presentation credibility"],
    ]

    metric_columns = ["Metric", "Meaning", "Better Direction", "Conflict Risk"]
    metric_rows = [
        ["event_sensitivity", "Detected seizures / total seizures", "Higher", "Often conflicts with event_far"],
        ["event_far", "False alarm events per hour", "Lower", "Lower FAR may reduce event_sensitivity"],
        ["specificity", "Correctly rejected interictal samples", "Higher", "May rise when the model becomes too conservative"],
        ["comfort", "Lead simplicity / wearability", "Higher", "Fewer leads may reduce information"],
        ["auc", "Ranking ability between preictal and interictal", "Higher", "Does not directly equal event-level utility"],
    ]

    add_table(ax, "1. Optimization Roadmap", roadmap_columns, roadmap_rows, [0.03, 0.46, 0.94, 0.40])
    add_table(ax, "2. Metric Meanings", metric_columns, metric_rows, [0.03, 0.17, 0.94, 0.20])

    fig.text(0.03, 0.12, "3. Suggested Final Targets", fontsize=15, fontweight="bold", ha="left")
    targets = [
        "event_sensitivity: 0.7 to 0.8",
        "event_far: 1 to 2 per hour",
        "specificity: keep near or above 0.98",
        "auc: stay above 0.6, preferably above 0.7",
        "Most patients should benefit, not only isolated best cases",
    ]
    y = 0.095
    for item in targets:
        fig.text(0.05, y, f"- {item}", fontsize=12, ha="left", color="#222222")
        y -= 0.026

    fig.text(
        0.03,
        0.015,
        "Bottom line: the final goal is not to maximize every metric, but to improve seizure detection while keeping false alarms under control.",
        fontsize=12,
        ha="left",
        color="#333333",
    )

    fig.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
