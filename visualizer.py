#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
visualizer.py - 实验结果可视化（所有实验通用）
"""
import os
import json
import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

try:
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
except Exception:
    pass


def plot_evolution(valid_results, output_dir, title='NSGA-II Evolution'):
    """图1：Pareto前沿演化曲线"""
    n = min(len(valid_results), 6)
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(title, fontsize=14, fontweight='bold')

    for idx in range(6):
        ax = axes[idx // 3, idx % 3]
        if idx < n:
            r = valid_results[idx]
            h = r['history']
            ax.plot(h['spec'], label='Specificity', color='#4CAF50', lw=2)
            ax.plot(h['comf'], label='Comfort',     color='#FF9800', lw=2)
            ax.axhline(0.7, color='red', ls='--', alpha=0.3, label='Target 0.7')
            ax.set_title(f"Patient {r['patient_id']}")
            ax.legend(fontsize=8)
        else:
            ax.set_visible(False)
            continue
        ax.set_xlabel('Generation')
        ax.set_ylabel('Value')
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1.1)

    plt.tight_layout()
    path = os.path.join(output_dir, '01_evolution.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


def plot_comparison(valid_results, output_dir, title='Results per Patient',
                    excluded_pids=None):
    """图2：各患者指标柱状图（excluded_pids中的患者标红，不参与均值）"""
    excluded_pids = excluded_pids or set()
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(title, fontsize=14, fontweight='bold')

    pids   = [r['patient_id'] for r in valid_results]
    x      = np.arange(len(pids))
    base_colors = {'specificity': '#4CAF50', 'comfort': '#FF9800',
                   'auc': '#9C27B0', 'event_sensitivity': '#2196F3'}
    pos    = [('specificity', axes[0,0]), ('comfort', axes[0,1]),
               ('auc', axes[1,0]), ('event_sensitivity', axes[1,1])]

    for metric, ax in pos:
        vals      = [r['test_results'][metric] for r in valid_results]
        bar_colors = ['#FF1744' if p in excluded_pids else base_colors[metric]
                      for p in pids]
        ax.bar(x, vals, color=bar_colors, edgecolor='black', alpha=0.85)
        # 均值只计算非排除患者
        avg_vals = [v for r, v in zip(valid_results, vals)
                    if r['patient_id'] not in excluded_pids]
        if avg_vals:
            mean_val = np.mean(avg_vals)
            ax.axhline(mean_val, color='red', ls='--', lw=2,
                       label=f"Mean ({mean_val:.3f})")
        ax.set_title(metric.capitalize())
        ax.set_xticks(x)
        tick_labels = [f"{p}*" if p in excluded_pids else p for p in pids]
        ax.set_xticklabels(tick_labels, rotation=45, ha='right', fontsize=8)
        ax.legend(fontsize=8)
        ax.set_ylim(0, 1.1)
        ax.grid(True, alpha=0.3, axis='y')

    # 添加图例说明
    fig.text(0.5, 0.01, '* excluded from mean (near-zero specificity)',
             ha='center', fontsize=9, color='#FF1744')
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    path = os.path.join(output_dir, '02_comparison.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


def plot_summary_table(valid_results, output_dir, title='Summary Table',
                       excluded_pids=None):
    """图3：汇总表格（含均值，excluded_pids患者标红且不计入均值）"""
    excluded_pids = excluded_pids or set()
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.axis('off')

    header = ['Patient', 'Specificity', 'Comfort', 'AUC', 'Event Sens.']
    rows   = [[f"{r['patient_id']}*" if r['patient_id'] in excluded_pids else r['patient_id'],
               f"{r['test_results']['specificity']:.3f}",
               f"{r['test_results']['comfort']:.3f}",
               f"{r['test_results'].get('auc', 0):.3f}",
               f"{r['test_results'].get('event_sensitivity', 0):.3f}"]
              for r in valid_results]

    avg_rs = [r for r in valid_results if r['patient_id'] not in excluded_pids]
    means = [
        'MEAN (excl.*)',
        f"{np.mean([r['test_results']['specificity'] for r in avg_rs]):.3f}" if avg_rs else 'N/A',
        f"{np.mean([r['test_results']['comfort']     for r in avg_rs]):.3f}" if avg_rs else 'N/A',
        f"{np.mean([r['test_results'].get('auc',0)   for r in avg_rs]):.3f}" if avg_rs else 'N/A',
        f"{np.mean([r['test_results'].get('event_sensitivity',0) for r in avg_rs]):.3f}" if avg_rs else 'N/A',
    ]

    data  = [header] + rows + [means]
    table = ax.table(cellText=data, cellLoc='center', loc='center',
                     colWidths=[0.18, 0.2, 0.2, 0.2, 0.2])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)

    for j in range(len(header)):
        table[(0, j)].set_facecolor('#1976D2')
        table[(0, j)].set_text_props(weight='bold', color='white')
        table[(len(data)-1, j)].set_facecolor('#E3F2FD')
        table[(len(data)-1, j)].set_text_props(weight='bold')

    # 将排除的患者行标红
    for i, r in enumerate(valid_results):
        if r['patient_id'] in excluded_pids:
            for j in range(len(header)):
                table[(i+1, j)].set_facecolor('#FFCDD2')
                table[(i+1, j)].set_text_props(color='#C62828')

    plt.title(title + '\n(* excluded from mean: near-zero specificity)',
              fontsize=12, fontweight='bold', pad=20)
    path = os.path.join(output_dir, '03_summary_table.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


def plot_ablation_bar(valid_results, output_dir, rf_results_path=None):
    """图4：消融对比柱状图（带/不带后处理）"""
    fig, ax = plt.subplots(figsize=(12, 7))
    fig.suptitle('Ablation: Effect of Post-Processing', fontsize=14, fontweight='bold')

    metrics = ['sensitivity', 'specificity', 'comfort', 'auc']
    no_post = [np.mean([r['test_results'][m] for r in valid_results]) for m in metrics]
    x = np.arange(len(metrics))
    w = 0.30

    if rf_results_path and os.path.exists(rf_results_path):
        with open(rf_results_path, 'r') as f:
            rf_data = json.load(f)
        rf_vals = [np.mean([r['test_results'][m] for r in rf_data['results']]) for m in metrics]
        ax.bar(x - w/2, rf_vals, w, label='RF + Postprocess',
               color='#FF5722', alpha=0.85, edgecolor='black')
        ax.bar(x + w/2, no_post, w, label='RF No Postprocess',
               color='#2196F3', alpha=0.85, edgecolor='black')
        for i, (rv, nv) in enumerate(zip(rf_vals, no_post)):
            ax.text(i - w/2, rv + 0.02, f'{rv:.3f}', ha='center', fontsize=9)
            ax.text(i + w/2, nv + 0.02, f'{nv:.3f}', ha='center', fontsize=9)
    else:
        bars = ax.bar(x, no_post, w*1.5, label='RF No Postprocess',
                      color='#2196F3', alpha=0.85, edgecolor='black')
        for bar, v in zip(bars, no_post):
            ax.text(bar.get_x() + bar.get_width()/2, v + 0.02,
                    f'{v:.3f}', ha='center', fontsize=10)

    ax.set_xticks(x)
    ax.set_xticklabels(['Sensitivity', 'Specificity', 'Comfort', 'AUC'], fontsize=12)
    ax.set_ylabel('Value', fontsize=12)
    ax.legend(fontsize=10)
    ax.set_ylim(0, 1.2)
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    path = os.path.join(output_dir, '04_ablation.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


def save_all(valid_results, output_dir,
             title_evo='NSGA-II Evolution',
             title_cmp='Results per Patient',
             title_tbl='Summary Table',
             rf_results_path=None,
             excluded_pids=None):
    """一键生成所有图表"""
    excluded_pids = excluded_pids or set()
    os.makedirs(output_dir, exist_ok=True)
    plot_evolution(valid_results, output_dir, title_evo)
    plot_comparison(valid_results, output_dir, title_cmp, excluded_pids=excluded_pids)
    plot_summary_table(valid_results, output_dir, title_tbl, excluded_pids=excluded_pids)
    if rf_results_path:
        plot_ablation_bar(valid_results, output_dir, rf_results_path)
    print(f"[OK] All figures saved to: {output_dir}")
