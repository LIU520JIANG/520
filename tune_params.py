#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
tune_params.py — 后处理参数调优（10个患者，三种方法）

流程：
  1. 对前10个患者各跑一次 NSGA-II，获取 RF 测试集原始概率
  2. 三种调参方法在10患者平均分数上寻优：
       方法1：Grid Search（穷举，全覆盖）
       方法2：Random Search（随机采样500次）
       方法3：Differential Evolution（进化算法，全局优化）
  3. 保存最优参数 → results/tune_params/best_params.json
  4. 生成6张对比图
"""
import os, json, time, warnings, itertools
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datetime import datetime
from scipy.optimize import differential_evolution
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import roc_curve, auc as sk_auc, roc_auc_score
warnings.filterwarnings('ignore')

from seizure_config import BASE_DIR, PATIENTS
from data_loader    import process_patient
from nsga2          import NSGA2Optimizer
from evaluator      import EvaluatorNoPost, BaseEvaluator
from postprocessor  import PostProcessor, compute_event_metrics

OUTPUT_DIR  = os.path.join(BASE_DIR, "results", "tune_params_5p")
CACHE_DIR   = os.path.join(BASE_DIR, "cache")
TUNE_PIDS   = [p for p in PATIENTS[:6] if p != 'chb02'][:5]  # 5患者，排除chb02
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── 参数空间 ──────────────────────────────────────────────────
# clf_threshold : 原始RF概率的二值化阈值（先把proba→0/1）
# fp_threshold  : 滑窗内正预测比例需达到此值才触发报警（0~1）
# fp_window     : 滑窗大小（样本数）
PARAM_BOUNDS = {'clf_threshold': (0.10, 0.80),
                'fp_threshold':  (0.10, 1.00),
                'fp_window':     (1, 6)}
GRID = {
    'clf_threshold': [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60],
    'fp_threshold':  [0.20, 0.33, 0.50, 0.67, 0.80, 1.00],  # 1/5,1/3,1/2,2/3,4/5,all
    'fp_window':     [1, 2, 3, 4, 5, 6],
}
N_RANDOM = 500
COLORS   = {'Grid Search': '#2196F3', 'Random Search': '#FF9800',
            'Differential Evolution': '#4CAF50'}

import sys
print(f"{'='*60}", flush=True)
print(f"  Param Tuning — {len(TUNE_PIDS)} patients: {TUNE_PIDS}", flush=True)
print(f"{'='*60}", flush=True)

# ═══════════════════════════════════════════════════════════════
# Step 1: 对每个患者跑 NSGA-II，收集 (proba, y_te)
# ═══════════════════════════════════════════════════════════════
all_probas = []   # list of dicts with flat and record-level validation probabilities

for i, pid in enumerate(TUNE_PIDS):
    print(f"\n[{i+1}/{len(TUNE_PIDS)}] {pid} — NSGA-II ...", flush=True)
    result = process_patient(pid, CACHE_DIR)
    if result is None:
        print(f"  Skipped (no data)", flush=True)
        continue
    train_data, val_data, test_data, _ = result
    print(f"  Train:{len(train_data)} Val:{len(val_data)} Test:{len(test_data)}", flush=True)

    evaluator = EvaluatorNoPost(train_data, val_data)
    optimizer = NSGA2Optimizer()
    pareto, _ = optimizer.evolve(evaluator.evaluate)

    valid = [ind for ind in pareto
             if not (ind.fitness[0] >= 0.99 and ind.fitness[1] >= 0.99)]
    if not valid: valid = pareto
    best = max(valid, key=lambda ind: (1-ind.fitness[0])*0.5
                                       +(1-ind.fitness[1])*0.35
                                       +(1-ind.fitness[2])*0.15)
    decoded = best.decode()
    print(f"  Val fitness: {np.round(best.fitness, 3)}", flush=True)

    # 用 train_data 训练 RF，在 val_data 上收集概率用于调参
    # （避免 test 集类别严重不平衡导致调参失效）
    ev = BaseEvaluator(train_data, val_data)
    X_tr, y_tr = ev.get_features(train_data, decoded)
    X_va, y_va = ev.get_features(val_data,   decoded)
    if len(X_tr) == 0 or len(X_va) == 0:
        print(f"  Skipped (empty features)", flush=True)
        continue
    if np.sum(y_va) < 2 or (len(y_va) - np.sum(y_va)) < 2:
        print(f"  Skipped (val too small/uniform)", flush=True)
        continue

    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr); X_va_s = sc.transform(X_va)
    weights = compute_class_weight('balanced', classes=np.unique(y_tr), y=y_tr)
    cw  = {int(c): w for c, w in zip(np.unique(y_tr), weights)}
    clf = RandomForestClassifier(n_estimators=200, max_depth=10,
                                  min_samples_split=5, min_samples_leaf=2,
                                  class_weight=cw, random_state=42, n_jobs=-1)
    clf.fit(X_tr_s, y_tr)
    prob_per_rec, _, labels_per_rec = ev.predict_records(
        clf, sc, val_data, decoded, use_post=False
    )
    if not prob_per_rec:
        print(f"  Skipped (empty record probabilities)", flush=True)
        continue
    proba = np.hstack(prob_per_rec)
    y_va = np.hstack(labels_per_rec)
    print(f"  Val Prob:[{proba.min():.2f},{proba.max():.2f}]  "
          f"Preictal:{int(y_va.sum())}/{len(y_va)}({100*y_va.mean():.0f}%)", flush=True)
    all_probas.append({
        'pid': pid,
        'proba': proba,
        'labels': y_va,
        'prob_per_rec': prob_per_rec,
        'labels_per_rec': labels_per_rec,
    })

print(f"\n  Valid patients for tuning: {len(all_probas)}/{len(TUNE_PIDS)}", flush=True)
if len(all_probas) == 0:
    raise RuntimeError("No valid patients!")


# ── 评估函数：所有患者平均 balanced score ─────────────────────
# 正确的三参数后处理流程：
#   Step1: clf_thr → raw binary prediction = (proba >= clf_thr)
#   Step2: 滑窗内正预测比例 = firing_rate = mean(raw in window)
#   Step3: fp_thr  → alarm = (firing_rate >= fp_thr)
#   Step4: refractory period
def evaluate_params(clf_thr, fp_thr, fp_win):
    fp_win = max(1, int(round(fp_win)))
    scores, sens_list, spec_list = [], [], []
    for proba, y_te, _ in all_probas:
        # Step 1: 原始概率 → 二值预测
        pred_raw = (proba >= clf_thr).astype(float)
        # Step 2+3: 滑窗平均后阈值 → 报警信号（PostProcessor接受二值输入）
        # 调参时不施加 refractory（refractory 是8分钟临床约束，不是待调参数）
        pp   = PostProcessor(threshold=fp_thr, window_size=fp_win)
        pred = pp.apply_firing_power(pred_raw)
        tp = np.sum((pred==1)&(y_te==1)); fn = np.sum((pred==0)&(y_te==1))
        tn = np.sum((pred==0)&(y_te==0)); fp_ = np.sum((pred==1)&(y_te==0))
        sens = tp/(tp+fn+1e-10); spec = tn/(tn+fp_+1e-10)
        sens_list.append(sens); spec_list.append(spec)
        # 几何均值：全负/全正预测时得0分，强制两个指标都不能为0
        scores.append(np.sqrt(sens * spec + 1e-10))
    return float(np.mean(sens_list)), float(np.mean(spec_list)), float(np.mean(scores))


# ═══════════════════════════════════════════════════════════════
# Step 2: 三种调参方法
# ═══════════════════════════════════════════════════════════════
results_by_method = {}

# 方法1: Grid Search
print("\n[Grid Search] ...", flush=True)
t0 = time.time()
grid_records = []
for clf_t, fp_t, fp_w in itertools.product(
        GRID['clf_threshold'], GRID['fp_threshold'], GRID['fp_window']):
    s, sp, sc_ = evaluate_params(clf_t, fp_t, fp_w)
    grid_records.append(dict(clf_thr=clf_t, fp_thr=fp_t, fp_win=fp_w,
                              sens=s, spec=sp, score=sc_))
grid_best = max(grid_records, key=lambda r: r['score'])
grid_time = time.time() - t0
print(f"  {len(grid_records)} combos, {grid_time:.1f}s", flush=True)
print(f"  Best: clf={grid_best['clf_thr']} fp={grid_best['fp_thr']} "
      f"win={grid_best['fp_win']}  Sens={grid_best['sens']:.4f} Spec={grid_best['spec']:.4f}", flush=True)
results_by_method['Grid Search'] = dict(best=grid_best, records=grid_records,
                                         time=grid_time, n_evals=len(grid_records))

# 方法2: Random Search
print(f"\n[Random Search] {N_RANDOM} samples ...", flush=True)
t0 = time.time()
rng = np.random.default_rng(42)
rand_records = []; rand_best_curve = []; cur_best = -1
for _ in range(N_RANDOM):
    clf_t = rng.uniform(*PARAM_BOUNDS['clf_threshold'])
    fp_t  = rng.uniform(*PARAM_BOUNDS['fp_threshold'])
    fp_w  = int(rng.integers(PARAM_BOUNDS['fp_window'][0], PARAM_BOUNDS['fp_window'][1]+1))
    s, sp, sc_ = evaluate_params(clf_t, fp_t, fp_w)
    rand_records.append(dict(clf_thr=clf_t, fp_thr=fp_t, fp_win=fp_w,
                              sens=s, spec=sp, score=sc_))
    cur_best = max(cur_best, sc_); rand_best_curve.append(cur_best)
rand_best = max(rand_records, key=lambda r: r['score'])
rand_time = time.time() - t0
print(f"  {N_RANDOM} samples, {rand_time:.1f}s", flush=True)
print(f"  Best: clf={rand_best['clf_thr']:.3f} fp={rand_best['fp_thr']:.3f} "
      f"win={rand_best['fp_win']}  Sens={rand_best['sens']:.4f} Spec={rand_best['spec']:.4f}", flush=True)
results_by_method['Random Search'] = dict(best=rand_best, records=rand_records,
                                           time=rand_time, n_evals=N_RANDOM,
                                           best_curve=rand_best_curve)

# 方法3: Differential Evolution
print("\n[Differential Evolution] ...", flush=True)
t0 = time.time()
de_history = []; de_best_curve = []; de_cur = -1

def de_obj(x):
    s, sp, sc_ = evaluate_params(x[0], x[1], x[2])
    de_history.append(dict(clf_thr=x[0], fp_thr=x[1], fp_win=int(round(x[2])),
                            sens=s, spec=sp, score=sc_))
    global de_cur
    de_cur = max(de_cur, sc_); de_best_curve.append(de_cur)
    return -sc_

de_result = differential_evolution(
    de_obj,
    [(0.10, 0.80), (0.10, 1.00), (1.0, 6.0)],
    maxiter=30, popsize=10, seed=42, tol=1e-4,
    mutation=(0.5, 1.0), recombination=0.7, polish=True
)
s_de, sp_de, sc_de = evaluate_params(*de_result.x)
de_best = dict(clf_thr=float(de_result.x[0]), fp_thr=float(de_result.x[1]),
                fp_win=int(round(de_result.x[2])),
                sens=s_de, spec=sp_de, score=sc_de)
de_time = time.time() - t0
print(f"  {len(de_history)} evals, {de_time:.1f}s", flush=True)
print(f"  Best: clf={de_best['clf_thr']:.3f} fp={de_best['fp_thr']:.3f} "
      f"win={de_best['fp_win']}  Sens={de_best['sens']:.4f} Spec={de_best['spec']:.4f}", flush=True)
results_by_method['Differential Evolution'] = dict(best=de_best, records=de_history,
                                                    time=de_time, n_evals=len(de_history),
                                                    best_curve=de_best_curve)

# ── 选最优 ────────────────────────────────────────────────────
best_method = max(results_by_method, key=lambda m: results_by_method[m]['best']['score'])
best        = results_by_method[best_method]['best']
print(f"\n{'='*60}")
print(f"  Best method : {best_method}")
print(f"  clf_threshold = {best['clf_thr']:.4f}")
print(f"  fp_threshold  = {best['fp_thr']:.4f}")
print(f"  fp_window     = {best['fp_win']}")
print(f"  Avg Sens={best['sens']:.4f}  Avg Spec={best['spec']:.4f}")
print(f"{'='*60}")

# ── 保存 best_params.json ─────────────────────────────────────
best_params = {
    'timestamp':     datetime.now().isoformat(),
    'patients_used': [p for _,_,p in all_probas],
    'best_method':   best_method,
    'clf_threshold': round(float(best['clf_thr']), 4),
    'fp_threshold':  round(float(best['fp_thr']),  4),
    'fp_window':     int(best['fp_win']),
    'avg_sensitivity': round(float(best['sens']), 4),
    'avg_specificity': round(float(best['spec']), 4),
    'balance_score':   round(float(best['score']), 4),
    'all_methods': {m: {'best_sens':  round(float(v['best']['sens']), 4),
                        'best_spec':  round(float(v['best']['spec']), 4),
                        'best_score': round(float(v['best']['score']), 4),
                        'n_evals':    v['n_evals'],
                        'time_sec':   round(v['time'], 2)}
                    for m, v in results_by_method.items()}
}
json_path = os.path.join(OUTPUT_DIR, 'best_params.json')
with open(json_path, 'w') as f:
    json.dump(best_params, f, indent=2)
print(f"\n  Saved: {json_path}")


# ═══════════════════════════════════════════════════════════════
# 绘图
# ═══════════════════════════════════════════════════════════════
methods = list(results_by_method.keys())

# ── 图1: 三种方法 Sens/Spec 柱状对比 ─────────────────────────
fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(len(methods)); w = 0.28
sens_v = [results_by_method[m]['best']['sens'] for m in methods]
spec_v = [results_by_method[m]['best']['spec'] for m in methods]
b1 = ax.bar(x-w/2, sens_v, w, label='Avg Sensitivity',
            color='#2196F3', edgecolor='black', alpha=0.85)
b2 = ax.bar(x+w/2, spec_v, w, label='Avg Specificity',
            color='#FF5722', edgecolor='black', alpha=0.85)
for bar in list(b1)+list(b2):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
            f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=10)
# 最优参数标注
for i, m in enumerate(methods):
    b = results_by_method[m]['best']
    ax.text(i, -0.10,
            f"clf={b['clf_thr']:.2f}\nfp={b['fp_thr']:.2f}\nwin={b['fp_win']}",
            ha='center', va='top', fontsize=8, color='gray')
ax.set_xticks(x); ax.set_xticklabels(methods, fontsize=11)
ax.set_ylabel('Score (avg over patients)'); ax.set_ylim(0, 1.2)
ax.set_title(f'Best Sens/Spec by Tuning Method ({len(all_probas)} patients)',
             fontweight='bold')
ax.axhline(0.7, color='gray', ls='--', alpha=0.4, label='Target 0.7')
ax.legend(); ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
p = os.path.join(OUTPUT_DIR, '01_method_comparison.png')
plt.savefig(p, dpi=150, bbox_inches='tight'); plt.close(); print(f"  Saved: {p}")

# ── 图2: 收敛曲线 ──────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle('Convergence of Tuning Methods', fontweight='bold')
for ax, m in zip(axes, ['Random Search', 'Differential Evolution']):
    c = results_by_method[m]['best_curve']
    ax.plot(c, color=COLORS[m], lw=2)
    ax.axhline(results_by_method[m]['best']['score'], color='red',
               ls='--', lw=1.5, label=f"Best={results_by_method[m]['best']['score']:.4f}")
    ax.set_xlabel('Evaluations'); ax.set_ylabel('Best Avg Balance Score')
    ax.set_title(m); ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout()
p = os.path.join(OUTPUT_DIR, '02_convergence.png')
plt.savefig(p, dpi=150, bbox_inches='tight'); plt.close(); print(f"  Saved: {p}")

# ── 图3: Grid Search 热力图（特异性 & 灵敏度） ───────────────
best_win = grid_best['fp_win']
clf_v = GRID['clf_threshold']; fp_v = GRID['fp_threshold']
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
fig.suptitle(f'Grid Search Heatmap  fp_win={best_win}  ({len(all_probas)} patients avg)',
             fontweight='bold')
for ax, metric, cmap, title in [(axes[0],'sens','Blues','Avg Sensitivity'),
                                  (axes[1],'spec','Reds', 'Avg Specificity')]:
    H = np.zeros((len(fp_v), len(clf_v)))
    for r in grid_records:
        if r['fp_win'] == best_win:
            H[fp_v.index(r['fp_thr']), clf_v.index(r['clf_thr'])] = r[metric]
    im = ax.imshow(H, cmap=cmap, aspect='auto', vmin=0, vmax=1, origin='lower')
    plt.colorbar(im, ax=ax)
    ax.set_xticks(range(len(clf_v))); ax.set_xticklabels(clf_v, rotation=45, fontsize=7)
    ax.set_yticks(range(len(fp_v)));  ax.set_yticklabels(fp_v, fontsize=8)
    ax.set_xlabel('Classification Threshold'); ax.set_ylabel('FP Threshold')
    ax.set_title(title, fontweight='bold')
    for i in range(len(fp_v)):
        for j in range(len(clf_v)):
            ax.text(j, i, f'{H[i,j]:.2f}', ha='center', va='center',
                    fontsize=6.5, color='white' if H[i,j]>0.65 else 'black')
    # 标最优格
    bi = fp_v.index(grid_best['fp_thr']); bj = clf_v.index(grid_best['clf_thr'])
    ax.add_patch(plt.Rectangle((bj-.5,bi-.5),1,1,fill=False,
                                edgecolor='lime',lw=2.5))
plt.tight_layout()
p = os.path.join(OUTPUT_DIR, '03_heatmap.png')
plt.savefig(p, dpi=150, bbox_inches='tight'); plt.close(); print(f"  Saved: {p}")

# ── 图4: ROC空间散点图（三方法叠加） ─────────────────────────
fig, ax = plt.subplots(figsize=(8, 7))
for m in methods:
    recs = results_by_method[m]['records']
    ax.scatter([1-r['spec'] for r in recs], [r['sens'] for r in recs],
               s=10, alpha=0.25, color=COLORS[m], label=m)
    b = results_by_method[m]['best']
    ax.scatter(1-b['spec'], b['sens'], s=220, marker='*',
               color=COLORS[m], edgecolors='black', lw=0.8, zorder=7)
ax.plot([0,1],[0,1],'k--',alpha=0.3)
ax.set_xlabel('FPR (1-Specificity)'); ax.set_ylabel('Sensitivity')
ax.set_xlim(0,1); ax.set_ylim(0,1)
ax.set_title(f'ROC Space — All Evaluations ({len(all_probas)} patients avg)',
             fontweight='bold')
ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
plt.tight_layout()
p = os.path.join(OUTPUT_DIR, '04_roc_space.png')
plt.savefig(p, dpi=150, bbox_inches='tight'); plt.close(); print(f"  Saved: {p}")

# ── 图5: 各患者 ROC 曲线（最优参数下） ───────────────────────
fig, ax = plt.subplots(figsize=(8, 7))
for proba, y_te, pid in all_probas:
    fpr_, tpr_, _ = roc_curve(y_te, proba)
    auc_ = sk_auc(fpr_, tpr_)
    ax.plot(fpr_, tpr_, lw=1.2, alpha=0.7, label=f'{pid} (AUC={auc_:.2f})')
ax.plot([0,1],[0,1],'k--',alpha=0.3)
ax.set_xlabel('FPR'); ax.set_ylabel('TPR (Sensitivity)')
ax.set_title('ROC Curves per Patient (RF raw probability)', fontweight='bold')
ax.legend(fontsize=7, ncol=2); ax.grid(True, alpha=0.3)
plt.tight_layout()
p = os.path.join(OUTPUT_DIR, '05_per_patient_roc.png')
plt.savefig(p, dpi=150, bbox_inches='tight'); plt.close(); print(f"  Saved: {p}")

# ── 图6: 效率对比（评估次数 + 用时 + 最优分数） ─────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle('Tuning Method Efficiency', fontweight='bold')
for ax, key, ylabel, fmt in [
        (axes[0], 'n_evals', 'Evaluations', '{:.0f}'),
        (axes[1], 'time', 'Time (s)', '{:.1f}s'),
        (axes[2], 'score', 'Best Avg Geomean Score', '{:.4f}')]:
    vals = [results_by_method[m]['best'][key] if key=='score'
            else results_by_method[m][key]     for m in methods]
    bars = axes[list(axes).index(ax)].bar(
        methods, vals, color=[COLORS[m] for m in methods],
        edgecolor='black', alpha=0.85)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()*1.01,
                fmt.format(v), ha='center', fontsize=10)
    ax.set_ylabel(ylabel); ax.grid(True, alpha=0.3, axis='y')
    ax.set_xticklabels(methods, fontsize=9)
plt.tight_layout()
p = os.path.join(OUTPUT_DIR, '06_efficiency.png')
plt.savefig(p, dpi=150, bbox_inches='tight'); plt.close(); print(f"  Saved: {p}")

# ═══════════════════════════════════════════════════════════════
# 参数-指标关系图（固定其他两个参数，单独扫描每个参数）
# ═══════════════════════════════════════════════════════════════
best_clf = round(float(best['clf_thr']), 3)
best_fp  = round(float(best['fp_thr']),  3)
best_win = int(best['fp_win'])

# ── 图7: clf_threshold 扫描（固定最优 fp_thr, fp_win）─────────
clf_sweep = np.linspace(0.10, 0.80, 30)
s7, sp7 = [], []
for c in clf_sweep:
    s_, sp_, _ = evaluate_params(c, best_fp, best_win)
    s7.append(s_); sp7.append(sp_)
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(clf_sweep, s7,  'b-o', ms=4, lw=2, label='Sensitivity')
ax.plot(clf_sweep, sp7, 'r-s', ms=4, lw=2, label='Specificity')
ax.axvline(best_clf, color='green', ls='--', lw=1.5, label=f'Best={best_clf}')
ax.set_xlabel('clf_threshold (raw RF probability cutoff)')
ax.set_ylabel('Score (avg over patients)')
ax.set_title(f'Sensitivity/Specificity vs clf_threshold\n'
             f'(fp_thr={best_fp}, fp_win={best_win}, n={len(all_probas)} patients)',
             fontweight='bold')
ax.legend(); ax.grid(True, alpha=0.3); ax.set_ylim(0, 1.05)
plt.tight_layout()
p = os.path.join(OUTPUT_DIR, '07_clf_threshold_sweep.png')
plt.savefig(p, dpi=150, bbox_inches='tight'); plt.close()
print(f"  Saved: {p}", flush=True)

# ── 图8: fp_threshold 扫描（固定最优 clf_thr, fp_win）─────────
fp_sweep = np.linspace(0.10, 1.00, 30)
s8, sp8 = [], []
for f in fp_sweep:
    s_, sp_, _ = evaluate_params(best_clf, f, best_win)
    s8.append(s_); sp8.append(sp_)
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(fp_sweep, s8,  'b-o', ms=4, lw=2, label='Sensitivity')
ax.plot(fp_sweep, sp8, 'r-s', ms=4, lw=2, label='Specificity')
ax.axvline(best_fp, color='green', ls='--', lw=1.5, label=f'Best={best_fp}')
ax.set_xlabel('fp_threshold (firing rate cutoff in window)')
ax.set_ylabel('Score (avg over patients)')
ax.set_title(f'Sensitivity/Specificity vs fp_threshold\n'
             f'(clf_thr={best_clf}, fp_win={best_win}, n={len(all_probas)} patients)',
             fontweight='bold')
ax.legend(); ax.grid(True, alpha=0.3); ax.set_ylim(0, 1.05)
plt.tight_layout()
p = os.path.join(OUTPUT_DIR, '08_fp_threshold_sweep.png')
plt.savefig(p, dpi=150, bbox_inches='tight'); plt.close()
print(f"  Saved: {p}", flush=True)

# ── 图9: fp_window 扫描（固定最优 clf_thr, fp_thr）───────────
win_sweep = list(range(1, 7))
s9, sp9 = [], []
for w in win_sweep:
    s_, sp_, _ = evaluate_params(best_clf, best_fp, w)
    s9.append(s_); sp9.append(sp_)
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(win_sweep, s9,  'b-o', ms=7, lw=2, label='Sensitivity')
ax.plot(win_sweep, sp9, 'r-s', ms=7, lw=2, label='Specificity')
ax.axvline(best_win, color='green', ls='--', lw=1.5, label=f'Best={best_win}')
ax.set_xlabel('fp_window (sliding window size, samples)')
ax.set_ylabel('Score (avg over patients)')
ax.set_title(f'Sensitivity/Specificity vs fp_window\n'
             f'(clf_thr={best_clf}, fp_thr={best_fp}, n={len(all_probas)} patients)',
             fontweight='bold')
ax.set_xticks(win_sweep); ax.legend(); ax.grid(True, alpha=0.3); ax.set_ylim(0, 1.05)
plt.tight_layout()
p = os.path.join(OUTPUT_DIR, '09_fp_window_sweep.png')
plt.savefig(p, dpi=150, bbox_inches='tight'); plt.close()
print(f"  Saved: {p}", flush=True)

# ── 图10: Sens-Spec 权衡曲线（扫描 clf_threshold）─────────────
fig, ax = plt.subplots(figsize=(7, 7))
ax.plot([1-v for v in sp7], s7, 'b-o', ms=5, lw=2, label='vary clf_thr')
for i, c in enumerate(clf_sweep[::5]):
    ax.annotate(f'{c:.2f}', (1-sp7[i*5], s7[i*5]),
                textcoords='offset points', xytext=(5, 3), fontsize=7)
b_s, b_sp, _ = evaluate_params(best_clf, best_fp, best_win)
ax.scatter(1-b_sp, b_s, s=200, marker='*', color='red', zorder=8, label=f'Best params')
ax.plot([0,1],[0,1],'k--', alpha=0.3)
ax.set_xlabel('FPR (1 - Specificity)'); ax.set_ylabel('Sensitivity')
ax.set_title('Sens-Spec Tradeoff Curve (clf_threshold sweep)', fontweight='bold')
ax.set_xlim(0,1); ax.set_ylim(0,1)
ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout()
p = os.path.join(OUTPUT_DIR, '10_sens_spec_tradeoff.png')
plt.savefig(p, dpi=150, bbox_inches='tight'); plt.close()
print(f"  Saved: {p}", flush=True)

# ── 图11: 各患者在最优参数下的 Sens/Spec 对比柱状图 ───────────
per_pat = []
for proba, y_va, pid in all_probas:
    pred_raw = (proba >= best['clf_thr']).astype(float)
    pp_tmp = PostProcessor(threshold=best['fp_thr'], window_size=best['fp_win'])
    pred_tmp = pp_tmp.apply_firing_power(pred_raw)
    tp = np.sum((pred_tmp==1)&(y_va==1)); fn = np.sum((pred_tmp==0)&(y_va==1))
    tn = np.sum((pred_tmp==0)&(y_va==0)); fp_ = np.sum((pred_tmp==1)&(y_va==0))
    per_pat.append({'pid': pid,
                    'sens': tp/(tp+fn+1e-10),
                    'spec': tn/(tn+fp_+1e-10)})
pids_label = [d['pid'] for d in per_pat]
x11 = np.arange(len(per_pat)); w11 = 0.35
fig, ax = plt.subplots(figsize=(10, 5))
b1 = ax.bar(x11-w11/2, [d['sens'] for d in per_pat], w11,
            color='#2196F3', edgecolor='black', alpha=0.85, label='Sensitivity')
b2 = ax.bar(x11+w11/2, [d['spec'] for d in per_pat], w11,
            color='#FF5722', edgecolor='black', alpha=0.85, label='Specificity')
for bar in list(b1)+list(b2):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
            f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=9)
ax.axhline(0.7, color='gray', ls='--', alpha=0.5, label='Target 0.7')
ax.set_xticks(x11); ax.set_xticklabels(pids_label, fontsize=10)
ax.set_ylabel('Score'); ax.set_ylim(0, 1.2)
ax.set_title(f'Per-Patient Sens/Spec under Best Params\n'
             f'clf={best["clf_thr"]:.3f}  fp_thr={best["fp_thr"]:.3f}  '
             f'fp_win={best["fp_win"]}', fontweight='bold')
ax.legend(); ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
p = os.path.join(OUTPUT_DIR, '11_per_patient_bar.png')
plt.savefig(p, dpi=150, bbox_inches='tight'); plt.close()
print(f"  Saved: {p}", flush=True)

# ── 图12: 3D Score Surface (clf_thr × fp_thr, 固定最优 fp_win) ─
from mpl_toolkits.mplot3d import Axes3D   # noqa: F401
CLF_FINE = np.linspace(0.10, 0.80, 20)
FP_FINE  = np.linspace(0.10, 1.00, 20)
Z12 = np.zeros((len(FP_FINE), len(CLF_FINE)))
for ii, fp_t in enumerate(FP_FINE):
    for jj, clf_t in enumerate(CLF_FINE):
        _, _, sc12 = evaluate_params(clf_t, fp_t, best_win)
        Z12[ii, jj] = sc12
X12, Y12 = np.meshgrid(CLF_FINE, FP_FINE)
fig = plt.figure(figsize=(10, 7))
ax3d = fig.add_subplot(111, projection='3d')
surf = ax3d.plot_surface(X12, Y12, Z12, cmap='viridis', alpha=0.85)
ax3d.scatter([best['clf_thr']], [best['fp_thr']], [best['score']],
             s=150, color='red', zorder=10, label='Best')
fig.colorbar(surf, ax=ax3d, shrink=0.5, label='Geomean Score')
ax3d.set_xlabel('clf_threshold'); ax3d.set_ylabel('fp_threshold')
ax3d.set_zlabel('Geomean √(S×Sp)')
ax3d.set_title(f'Score Surface  fp_win={best_win}  ({len(all_probas)} patients)',
               fontweight='bold')
ax3d.legend()
plt.tight_layout()
p = os.path.join(OUTPUT_DIR, '12_score_surface_3d.png')
plt.savefig(p, dpi=150, bbox_inches='tight'); plt.close()
print(f"  Saved: {p}", flush=True)

print(f"\n{'='*60}", flush=True)
print(f"  All done. Results: {OUTPUT_DIR}", flush=True)
print(f"{'='*60}", flush=True)
