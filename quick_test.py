#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
quick_test.py
单患者快速调参 + 全套可视化
  - NSGA-II 跑两次：① NoPost个体  ② WithPost个体
  - 在测试集原始概率上扫描参数，生成：
      1. ROC 曲线（两个个体）
      2. 灵敏度 / 特异性 vs 分类阈值 折线图
      3. fp_threshold × fp_window 热力图（特异性 & 灵敏度）
      4. 最优参数组合柱状图
      5. 参数扫描散点图（ROC空间）
"""
import os, json, warnings, itertools
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from datetime import datetime
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import roc_curve, auc as sk_auc
warnings.filterwarnings('ignore')

from seizure_config import BASE_DIR, PATIENTS
from data_loader    import process_patient
from nsga2          import NSGA2Optimizer
from evaluator      import EvaluatorWithPost, EvaluatorNoPost, BaseEvaluator
from postprocessor  import PostProcessor

OUTPUT_DIR = os.path.join(BASE_DIR, "results", "quick_test")
CACHE_DIR  = os.path.join(BASE_DIR, "cache")
os.makedirs(OUTPUT_DIR, exist_ok=True)

PID = PATIENTS[0]  # chb01

# 扫描范围
CLF_THRESHOLDS = np.arange(0.10, 0.85, 0.05).round(2).tolist()
FP_THRESHOLDS  = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60]
FP_WINDOWS     = [1, 2, 3, 4, 5]

# ─────────────────────────────────────────────────────────────
print(f"{'='*55}")
print(f"  Quick Test — {PID}")
print(f"{'='*55}")

result = process_patient(PID, CACHE_DIR)
train_data, val_data, test_data, _ = result
print(f"  Train:{len(train_data)} Val:{len(val_data)} Test:{len(test_data)}")


# ── 辅助：NSGA-II → RF → 测试集原始概率 ─────────────────────
def run_nsga2_get_proba(eval_cls, label):
    print(f"\n[NSGA-II] {label} ...")
    evaluator = eval_cls(train_data, val_data)
    optimizer = NSGA2Optimizer()
    pareto, _ = optimizer.evolve(evaluator.evaluate)

    valid = [ind for ind in pareto
             if not (ind.fitness[0] >= 0.99 and ind.fitness[1] >= 0.99)]
    if not valid:
        valid = pareto
    best = max(valid, key=lambda ind: (1-ind.fitness[0])*0.5
                                      +(1-ind.fitness[1])*0.35
                                      +(1-ind.fitness[2])*0.15)
    decoded = best.decode()
    print(f"  Best val fitness: {np.round(best.fitness, 3)}")

    ev = BaseEvaluator(train_data + val_data, test_data)
    X_tr, y_tr = ev.get_features(train_data + val_data, decoded)
    X_te, y_te = ev.get_features(test_data, decoded)

    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr)
    X_te_s = sc.transform(X_te)

    weights = compute_class_weight('balanced', classes=np.unique(y_tr), y=y_tr)
    cw = {int(c): w for c, w in zip(np.unique(y_tr), weights)}
    clf = RandomForestClassifier(n_estimators=200, max_depth=10,
                                  min_samples_split=5, min_samples_leaf=2,
                                  class_weight=cw, random_state=42, n_jobs=-1)
    clf.fit(X_tr_s, y_tr)
    proba = clf.predict_proba(X_te_s)[:, 1]
    print(f"  Prob range: [{proba.min():.3f}, {proba.max():.3f}]  "
          f"Preictal:{int(y_te.sum())}/{len(y_te)}")
    return proba, y_te, clf, X_te_s


# ── 辅助：参数扫描 ────────────────────────────────────────────
def param_sweep(proba, y_te):
    """返回所有(clf_thr, fp_thr, fp_win) → (sens, spec) 记录"""
    records = []
    for clf_thr, fp_thr, fp_win in itertools.product(
            CLF_THRESHOLDS, FP_THRESHOLDS, FP_WINDOWS):
        pp  = PostProcessor(threshold=fp_thr, window_size=fp_win)
        fp_out = pp.apply_firing_power(proba)
        pred   = pp.apply_refractory((fp_out >= clf_thr).astype(int))

        tp = np.sum((pred==1)&(y_te==1))
        tn = np.sum((pred==0)&(y_te==0))
        fp = np.sum((pred==1)&(y_te==0))
        fn = np.sum((pred==0)&(y_te==1))
        sens = tp / (tp + fn + 1e-10)
        spec = tn / (tn + fp + 1e-10)
        records.append(dict(clf_thr=clf_thr, fp_thr=fp_thr, fp_win=fp_win,
                            sens=sens, spec=spec,
                            score=0.5*sens+0.5*spec))
    return records


# ════════════════════════════════════════════════════════════
#  跑两次 NSGA-II
# ════════════════════════════════════════════════════════════
proba_no,   y_te_no,   clf_no,   Xte_no   = run_nsga2_get_proba(EvaluatorNoPost,   "EvaluatorNoPost")
proba_post, y_te_post, clf_post, Xte_post = run_nsga2_get_proba(EvaluatorWithPost, "EvaluatorWithPost(fixed)")

print("\n[Sweep] Scanning parameters ...")
recs_no   = param_sweep(proba_no,   y_te_no)
recs_post = param_sweep(proba_post, y_te_post)

# 最优组合
best_no   = max(recs_no,   key=lambda r: r['score'])
best_post = max(recs_post, key=lambda r: r['score'])
print(f"  NoPost   best: clf={best_no['clf_thr']:.2f} fp_thr={best_no['fp_thr']} "
      f"win={best_no['fp_win']}  Sens={best_no['sens']:.4f} Spec={best_no['spec']:.4f}")
print(f"  WithPost best: clf={best_post['clf_thr']:.2f} fp_thr={best_post['fp_thr']} "
      f"win={best_post['fp_win']}  Sens={best_post['sens']:.4f} Spec={best_post['spec']:.4f}")


# ════════════════════════════════════════════════════════════
#  图1 — ROC 曲线（两个个体）
# ════════════════════════════════════════════════════════════
fpr_no,  tpr_no,  _ = roc_curve(y_te_no,   proba_no)
fpr_po,  tpr_po,  _ = roc_curve(y_te_post, proba_post)
auc_no   = sk_auc(fpr_no,  tpr_no)
auc_po   = sk_auc(fpr_po,  tpr_po)

fig, ax = plt.subplots(figsize=(7, 6))
ax.plot(fpr_no, tpr_no, 'b-', lw=2,
        label=f'NoPost individual (AUC={auc_no:.3f})')
ax.plot(fpr_po, tpr_po, 'r-', lw=2,
        label=f'WithPost individual (AUC={auc_po:.3f})')
ax.plot([0,1],[0,1],'k--', alpha=0.4, label='Random')
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate (Sensitivity)', fontsize=12)
ax.set_title(f'ROC Curve — Patient {PID}', fontsize=13, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()
p = os.path.join(OUTPUT_DIR, '01_roc_curve.png')
plt.savefig(p, dpi=150, bbox_inches='tight'); plt.close()
print(f"\n  Saved: {p}")


# ════════════════════════════════════════════════════════════
#  图2 — Sens/Spec vs 分类阈值（固定最优 fp_thr & fp_win）
# ════════════════════════════════════════════════════════════
def threshold_curve(proba, y_te, fp_thr, fp_win):
    sens_list, spec_list = [], []
    pp = PostProcessor(threshold=fp_thr, window_size=fp_win)
    fp_out = pp.apply_firing_power(proba)
    for thr in CLF_THRESHOLDS:
        pred = pp.apply_refractory((fp_out >= thr).astype(int))
        tp = np.sum((pred==1)&(y_te==1)); fn = np.sum((pred==0)&(y_te==1))
        tn = np.sum((pred==0)&(y_te==0)); fp_ = np.sum((pred==1)&(y_te==0))
        sens_list.append(tp/(tp+fn+1e-10))
        spec_list.append(tn/(tn+fp_+1e-10))
    return sens_list, spec_list

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle(f'Sensitivity & Specificity vs Classification Threshold — {PID}',
             fontsize=12, fontweight='bold')

for ax, (proba, y_te, fp_thr, fp_win, label, color) in zip(
        axes,
        [(proba_no,   y_te_no,   best_no['fp_thr'],   best_no['fp_win'],
          'NoPost individual',   'blue'),
         (proba_post, y_te_post, best_post['fp_thr'], best_post['fp_win'],
          'WithPost individual', 'red')]):
    s, sp = threshold_curve(proba, y_te, fp_thr, fp_win)
    ax.plot(CLF_THRESHOLDS, s,  'o-', color=color,   lw=2, label='Sensitivity')
    ax.plot(CLF_THRESHOLDS, sp, 's--', color='green', lw=2, label='Specificity')
    ax.axvline(fp_thr, color='gray', linestyle=':', alpha=0.6, label=f'FP thr={fp_thr}')
    ax.set_xlabel('Classification Threshold', fontsize=11)
    ax.set_ylabel('Score', fontsize=11)
    ax.set_title(label, fontsize=11)
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1.05)

plt.tight_layout()
p = os.path.join(OUTPUT_DIR, '02_threshold_curve.png')
plt.savefig(p, dpi=150, bbox_inches='tight'); plt.close()
print(f"  Saved: {p}")


# ════════════════════════════════════════════════════════════
#  图3 — 热力图：fp_threshold × fp_window → Sens & Spec
#         (取最优 clf_threshold)
# ════════════════════════════════════════════════════════════
def build_heatmap(records, metric, best_clf_thr):
    H = np.zeros((len(FP_THRESHOLDS), len(FP_WINDOWS)))
    for r in records:
        if abs(r['clf_thr'] - best_clf_thr) < 0.001:
            i = FP_THRESHOLDS.index(r['fp_thr'])
            j = FP_WINDOWS.index(r['fp_win'])
            H[i, j] = r[metric]
    return H

fig, axes = plt.subplots(2, 2, figsize=(13, 10))
fig.suptitle(f'Parameter Heatmaps (clf_thr fixed at best) — {PID}',
             fontsize=13, fontweight='bold')

configs = [
    (axes[0,0], recs_no,   best_no['clf_thr'],   'sens', 'NoPost — Sensitivity',   'Blues'),
    (axes[0,1], recs_no,   best_no['clf_thr'],   'spec', 'NoPost — Specificity',   'Reds'),
    (axes[1,0], recs_post, best_post['clf_thr'], 'sens', 'WithPost — Sensitivity', 'Blues'),
    (axes[1,1], recs_post, best_post['clf_thr'], 'spec', 'WithPost — Specificity', 'Reds'),
]
for ax, recs, clf_thr, metric, title, cmap in configs:
    H = build_heatmap(recs, metric, clf_thr)
    im = ax.imshow(H, cmap=cmap, aspect='auto', vmin=0, vmax=1, origin='lower')
    plt.colorbar(im, ax=ax)
    ax.set_xticks(range(len(FP_WINDOWS)));   ax.set_xticklabels(FP_WINDOWS)
    ax.set_yticks(range(len(FP_THRESHOLDS))); ax.set_yticklabels(FP_THRESHOLDS)
    ax.set_xlabel('FP Window Size'); ax.set_ylabel('FP Threshold')
    ax.set_title(f'{title} (clf={clf_thr:.2f})', fontsize=10, fontweight='bold')
    for i in range(len(FP_THRESHOLDS)):
        for j in range(len(FP_WINDOWS)):
            ax.text(j, i, f'{H[i,j]:.2f}', ha='center', va='center',
                    fontsize=8, color='white' if H[i,j] > 0.6 else 'black')

plt.tight_layout()
p = os.path.join(OUTPUT_DIR, '03_heatmap.png')
plt.savefig(p, dpi=150, bbox_inches='tight'); plt.close()
print(f"  Saved: {p}")


# ════════════════════════════════════════════════════════════
#  图4 — ROC空间散点图（所有参数组合）
# ════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle(f'All Parameter Combos in ROC Space — {PID}',
             fontsize=12, fontweight='bold')

for ax, recs, best, label in [
        (axes[0], recs_no,   best_no,   'NoPost individual'),
        (axes[1], recs_post, best_post, 'WithPost individual')]:

    fpr_vals = [1 - r['spec'] for r in recs]
    tpr_vals = [r['sens']     for r in recs]
    scores   = [r['score']    for r in recs]
    win_vals = [r['fp_win']   for r in recs]

    sc = ax.scatter(fpr_vals, tpr_vals, c=scores, cmap='RdYlGn',
                    s=30, alpha=0.6, edgecolors='none', vmin=0, vmax=1)
    plt.colorbar(sc, ax=ax, label='Balance Score')

    ax.scatter(1-best['spec'], best['sens'], c='red', s=250,
               marker='*', zorder=6, label='Best combo')
    ax.annotate(f"  Sens={best['sens']:.2f}\n  Spec={best['spec']:.2f}\n"
                f"  clf={best['clf_thr']:.2f}\n  fp={best['fp_thr']},win={best['fp_win']}",
                xy=(1-best['spec'], best['sens']),
                fontsize=8, color='darkred',
                xytext=(0.05, 0.85), textcoords='axes fraction',
                arrowprops=dict(arrowstyle='->', color='darkred', lw=1.2))

    ax.plot([0,1],[0,1],'k--', alpha=0.3)
    ax.set_xlabel('False Positive Rate (1-Specificity)', fontsize=11)
    ax.set_ylabel('Sensitivity', fontsize=11)
    ax.set_title(label, fontsize=11)
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)

plt.tight_layout()
p = os.path.join(OUTPUT_DIR, '04_roc_space_scatter.png')
plt.savefig(p, dpi=150, bbox_inches='tight'); plt.close()
print(f"  Saved: {p}")


# ════════════════════════════════════════════════════════════
#  图5 — 最优配置 Sens/Spec 柱状图对比
# ════════════════════════════════════════════════════════════
# 每个 fp_window 取最优 (clf_thr, fp_thr) 组合
def best_per_window(records):
    results = []
    for win in FP_WINDOWS:
        sub = [r for r in records if r['fp_win'] == win]
        best = max(sub, key=lambda r: r['score'])
        results.append(best)
    return results

bpw_no   = best_per_window(recs_no)
bpw_post = best_per_window(recs_post)

x   = np.arange(len(FP_WINDOWS))
w   = 0.18
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle(f'Best Sens/Spec per Window Size — {PID}',
             fontsize=12, fontweight='bold')

for ax, bpw, title in [(axes[0], bpw_no, 'NoPost individual'),
                        (axes[1], bpw_post, 'WithPost individual')]:
    sens_v = [r['sens'] for r in bpw]
    spec_v = [r['spec'] for r in bpw]
    bars1 = ax.bar(x - w/2, sens_v, w*0.9, label='Sensitivity',
                   color='#2196F3', edgecolor='black', alpha=0.85)
    bars2 = ax.bar(x + w/2, spec_v, w*0.9, label='Specificity',
                   color='#FF5722', edgecolor='black', alpha=0.85)

    # 标数值
    for bar in bars1 + bars2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.01,
                f'{h:.2f}', ha='center', va='bottom', fontsize=8)

    # 标注每个窗口的最优参数
    for i, r in enumerate(bpw):
        ax.text(i, -0.08, f"clf={r['clf_thr']:.2f}\nfp={r['fp_thr']}",
                ha='center', va='top', fontsize=7, color='gray')

    ax.axhline(0.7, color='green', linestyle='--', alpha=0.5, label='Target 0.7')
    ax.set_xticks(x); ax.set_xticklabels([f'win={w}' for w in FP_WINDOWS])
    ax.set_ylabel('Score'); ax.set_ylim(0, 1.15)
    ax.set_title(title, fontsize=11)
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
p = os.path.join(OUTPUT_DIR, '05_best_per_window.png')
plt.savefig(p, dpi=150, bbox_inches='tight'); plt.close()
print(f"  Saved: {p}")


# ════════════════════════════════════════════════════════════
#  图6 — fp_threshold 对 Sens/Spec 的折线影响（固定最优 win）
# ════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle(f'Effect of FP Threshold on Sens/Spec — {PID}',
             fontsize=12, fontweight='bold')

for ax, recs, best, title in [
        (axes[0], recs_no,   best_no,   'NoPost individual'),
        (axes[1], recs_post, best_post, 'WithPost individual')]:
    best_win = best['fp_win']
    sub = [r for r in recs if r['fp_win']==best_win
           and abs(r['clf_thr'] - best['clf_thr']) < 0.001]
    sub.sort(key=lambda r: r['fp_thr'])
    fp_vals  = [r['fp_thr'] for r in sub]
    sens_v   = [r['sens']   for r in sub]
    spec_v   = [r['spec']   for r in sub]

    ax.plot(fp_vals, sens_v, 'bo-', lw=2, markersize=7, label='Sensitivity')
    ax.plot(fp_vals, spec_v, 'rs-', lw=2, markersize=7, label='Specificity')
    ax.fill_between(fp_vals, sens_v, spec_v, alpha=0.1, color='purple',
                    label='Gap')
    ax.axvline(best['fp_thr'], color='gray', linestyle=':',
               label=f"Best fp_thr={best['fp_thr']}")
    ax.set_xlabel('FP Threshold', fontsize=11)
    ax.set_ylabel('Score', fontsize=11)
    ax.set_title(f'{title} (win={best_win}, clf={best["clf_thr"]:.2f})', fontsize=10)
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1.05)

plt.tight_layout()
p = os.path.join(OUTPUT_DIR, '06_fp_threshold_effect.png')
plt.savefig(p, dpi=150, bbox_inches='tight'); plt.close()
print(f"  Saved: {p}")


# ════════════════════════════════════════════════════════════
#  保存 JSON
# ════════════════════════════════════════════════════════════
out = {
    'timestamp': datetime.now().isoformat(),
    'patient': PID,
    'auc_no_post':   round(float(auc_no), 4),
    'auc_with_post': round(float(auc_po), 4),
    'best_no_post':  {k: (round(float(v),4) if isinstance(v,float) else v)
                      for k,v in best_no.items()},
    'best_with_post':{k: (round(float(v),4) if isinstance(v,float) else v)
                      for k,v in best_post.items()},
}
with open(os.path.join(OUTPUT_DIR, 'quick_test_results.json'), 'w') as f:
    json.dump(out, f, indent=2)

print(f"\n{'='*55}")
print(f"  All figures saved to: {OUTPUT_DIR}")
print(f"{'='*55}")
print(f"\n  NoPost   → Sens={best_no['sens']:.4f}  Spec={best_no['spec']:.4f}")
print(f"  WithPost → Sens={best_post['sens']:.4f}  Spec={best_post['spec']:.4f}")
print(f"  AUC: NoPost={auc_no:.4f}  WithPost={auc_po:.4f}")
