#!/usr/bin/env python
# -*- coding: utf-8 -*-
import os

import matplotlib.pyplot as plt
from matplotlib import font_manager as fm


BASE_DIR = r"C:\Program Files\project\liu\02-我的代码\模块化实验代码"
OUTPUT_PATH = os.path.join(BASE_DIR, "final_optimization_roadmap_zh.png")
FONT_PATH = r"C:\Windows\Fonts\msyh.ttc"


def set_chinese_font():
    if os.path.exists(FONT_PATH):
        font_prop = fm.FontProperties(fname=FONT_PATH)
        plt.rcParams["font.family"] = font_prop.get_name()
    plt.rcParams["axes.unicode_minus"] = False


def style_table(table):
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#666666")
        cell.set_linewidth(0.8)
        cell.get_text().set_wrap(True)
        if row == 0:
            cell.set_facecolor("#DCEAF7")
            cell.set_text_props(weight="bold")
        else:
            cell.set_facecolor("#FAFAFA" if row % 2 == 0 else "#F1F6FB")


def main():
    set_chinese_font()

    fig = plt.figure(figsize=(22, 13), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")

    fig.text(
        0.03,
        0.965,
        "最终阶段优化路线图",
        fontsize=24,
        fontweight="bold",
        ha="left",
        va="top",
    )
    fig.text(
        0.03,
        0.935,
        "核心目标是在控制误报率的前提下，提高发作检出率，并提升患者层面的稳定性。",
        fontsize=13,
        ha="left",
        va="top",
        color="#444444",
    )

    roadmap_columns = ["优先级", "目标", "为什么先做", "具体怎么做", "期望改善"]
    roadmap_rows = [
        ["1", "优化 event_sensitivity 与 event_far 的平衡", "这是主任务指标，决定系统是否有实际价值", "固定主实验框架，系统扫描 clf_threshold / fp_threshold / fp_window，优先选择低 FAR 解", "提高检出率，同时压低误报"],
        ["2", "改善难例患者 chb01 / chb04 / chb06", "当前患者间差异较大，最终结果不稳", "单独分析这些患者的导联、特征组和阈值，做 patient-specific 对比", "减少“部分患者有效、部分患者失效”"],
        ["3", "联合优化后处理参数和 MOEA 预算", "已经证明两者都会影响最终结果", "在固定患者集上联合比较 pop_size / generations / 后处理参数", "找到更稳的组合，而不是只调单个点"],
        ["4", "优化导联与特征组合", "如果前端表示能力不足，后面的阈值很难完全补救", "对难例放宽 lead 搜索，比较 feature group 贡献，并做小规模消融", "改善 AUC 和事件级指标上限"],
    ]

    ax.text(0.03, 0.885, "1. 优化路线图", fontsize=16, fontweight="bold", ha="left", va="bottom", transform=ax.transAxes)
    table1 = ax.table(
        cellText=roadmap_rows,
        colLabels=roadmap_columns,
        cellLoc="left",
        colLoc="left",
        bbox=[0.02, 0.47, 0.96, 0.38],
    )
    style_table(table1)
    try:
        table1.auto_set_column_width(col=list(range(len(roadmap_columns))))
    except Exception:
        pass

    metric_columns = ["指标", "含义", "越大/越小", "是否会与其他指标冲突"]
    metric_rows = [
        ["event_sensitivity", "发作事件检出率，检出的发作数 / 总发作数", "越大越好", "会和 event_far 冲突，报得更激进通常更容易误报"],
        ["event_far", "每小时误报警事件数", "越小越好", "会和 event_sensitivity 冲突，压误报太狠会漏报"],
        ["specificity", "样本级特异度，间期样本中判对为非发作的比例", "越大越好", "可能和 event_sensitivity 冲突，过保守时会很高"],
        ["comfort", "导联配置的舒适度/简化程度", "越大越好", "会和效果指标冲突，导联太少可能损失信息"],
        ["auc", "模型区分 preictal 和 interictal 的排序能力", "越大越好", "不直接等于事件级效果，和后处理指标不是一回事"],
    ]

    ax.text(0.03, 0.39, "2. 指标解释", fontsize=16, fontweight="bold", ha="left", va="bottom", transform=ax.transAxes)
    table2 = ax.table(
        cellText=metric_rows,
        colLabels=metric_columns,
        cellLoc="left",
        colLoc="left",
        bbox=[0.02, 0.18, 0.96, 0.18],
    )
    style_table(table2)
    try:
        table2.auto_set_column_width(col=list(range(len(metric_columns))))
    except Exception:
        pass

    fig.text(0.03, 0.12, "3. 建议的最终目标", fontsize=16, fontweight="bold", ha="left")
    targets = [
        "event_sensitivity：达到 0.7 到 0.8。",
        "event_far：尽量压到 1/h 到 2/h。",
        "specificity：尽量保持在 0.98 以上。",
        "AUC：尽量稳定在 0.6 以上，更好是 0.7 以上。",
    ]
    y = 0.095
    for item in targets:
        fig.text(0.05, y, f"- {item}", fontsize=12, ha="left", color="#222222")
        y -= 0.026

    fig.text(
        0.03,
        0.015,
        "一句话概括：最终目标不是把所有指标都拉满，而是在控制误报的前提下，尽量提高发作检出率，并让更多患者稳定受益。",
        fontsize=12,
        ha="left",
        color="#333333",
    )

    fig.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
