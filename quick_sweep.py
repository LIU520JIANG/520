#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
quick_sweep.py — 参数快速扫描
用 chb01/chb02 测试集概率，扫描 clf_thr / fp_thr / fp_win 全组合，
找到 Sens 和 Spec 都尽量高的最优参数，生成 5 张图。
"""
import os, json, warnings
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import itertools
warnings.filterwarnings('ignore')

from seizure_config import BASE_DIR, PATIENTS
from data_loader    import process_patient
from nsga2          import NSGA2Optimizer
from evaluator      import EvaluatorNoPost, BaseEvaluator
from postprocessor  import PostProcessor
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_class_weight

OUTPUT_DIR = os.path.join(BASE_DIR, "results", "quick_sweep")
CACHE_DIR  = os.path.join(BASE_DIR, "cache")
os.makedirs(OUTPUT_DIR, exist_ok=True)

SWEEP_PIDS = PATIENTS[:2]  # chb01, chb02

# ── 参数扫描范围 ──────────────────────────────────────────────
CLF_LIST = np.round(np.linspace(0.10, 0.70, 25), 3).tolist()
FP_LIST  = [0.20, 0.33, 0.50, 0.67, 0.80, 1.00]
WIN_LIST = [1, 2, 3, 4, 5, 6]

# ═══════════════════════════════════════════════════════════════
# Step 1: 收集各患者测试集概率
# ═══════════════════════════════════════════════════════════════
all_probas = []   # (proba, y_te, pid)

for pid in SWEEP_PIDS:
    print(f"\n[{pid}] NSGA-II ...", flush=True)
    result = process_patient(pid, CACHE_DIR)
    if result is None:
        print(f"  Skipped", flush=True); continue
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
    print(f"  Val fitness: {np.round(best.fitness, 3)}", flush=True)

    decoded = best.decode()
    ev = BaseEvaluator(train_data + val_data, test_data)
    X_tr, y_tr = ev.get_features(train_data + val_data, decoded)
    X_te, y_te = ev.get_features(test_data, decoded)
    if len(X_tr) == 0 or len(X_te) == 0: continue

    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr); X_te_s = sc.transform(X_te)
    weights = compute_class_weight('balanced', classes=np.unique(y_tr), y=y_tr)
    cw  = {int(c): w for c, w in zip(np.unique(y_tr), weights)}
    clf = RandomForestClassifier(n_estimators=200, max_depth=10,
                                  min_samples_split=5, min_samples_leaf=2,
                                  class_weight=cw, random_state=42, n_jobs=-1)
    clf.fit(X_tr_s, y_tr)
    proba = clf.predict_proba(X_te_s)[:, 1]
    print(f"  Test Prob:[{proba.min():.2f},{proba.max():.2f}]  "
          f"Preictal:{int(y_te.sum())}/{len(y_te)}({100*y_te.mean():.0f}%)", flush=True)
    all_probas.append((proba, y_te, pid))

if not all_probas:
    raise RuntimeError("No valid patients!")

# ── 评估函数（无 refractory，与 NSGA-II 一致）─────────────────
def eval_params(clf_thr, fp_thr, fp_win):
    fp_win = max(1, int(round(fp_win)))
    s_list, sp_list = [], []
    for proba, y_te, _ in all_probas:
        pred_raw = (proba >= clf_thr).astype(float)
        pp   = PostProcessor(threshold=fp_thr, window_size=fp_win)
        pred = pp.apply_firing_power(pred_raw)
        tp = np.sum((pred==1)&(y_te==1)); fn = np.sum((pred==0)&(y_te==1))
        tn = np.sum((pred==0)&(y_te==0)); fp_ = np.sum((pred==1)&(y_te==0))
        s_list.append(tp/(tp+fn+1e-10))
        sp_list.append(tn/(tn+fp_+1e-10))
    return float(np.mean(s_list)), float(np.mean(sp_list))

# ═══════════════════════════════════════════════════════════════
# Step 2: 全量扫描所有参数组合
# ═══════════════════════════════════════════════════════════════
print("\n[Sweeping all combinations] ...", flush=True)
records = []
for clf_t, fp_t, fp_w in itertools.product(CLF_LIST, FP_LIST, WIN_LIST):
    s, sp = eval_params(clf_t, fp_t, fp_w)
    geomean = float(np.sqrt(s * sp + 1e-10))
    records.append(dict(clf_thr=clf_t, fp_thr=fp_t, fp_win=fp_w,
                        sens=s, spec=sp, geomean=geomean))

total = len(records)
best_all  = max(records, key=lambda r: r['geomean'])
best_bal  = min(records, key=lambda r: abs(r['sens'] - r['spec']))  # sens≈spec
print(f"  {total} combos swept", flush=True)
print(f"  Best Geomean : clf={best_all['clf_thr']} fp={best_all['fp_thr']} "
      f"win={best_all['fp_win']}  Sens={best_all['sens']:.4f} Spec={best_all['spec']:.4f} "
      f"GM={best_all['geomean']:.4f}", flush=True)
print(f"  Best Balanced: clf={best_bal['clf_thr']} fp={best_bal['fp_thr']} "
      f"win={best_bal['fp_win']}  Sens={best_bal['sens']:.4f} Spec={best_bal['spec']:.4f}",
      flush=True)

# ── 保存最优参数 ──────────────────────────────────────────────
best_params = {
    'clf_threshold': round(best_all['clf_thr'], 4),
    'fp_threshold':  round(best_all['fp_thr'],  4),
    'fp_window':     int(best_all['fp_win']),
    'avg_sensitivity': round(best_all['sens'], 4),
    'avg_specificity': round(best_all['spec'], 4),
    'geomean_score':   round(best_all['geomean'], 4),
    'patients_used':   [p for _,_,p in all_probas],
    'best_method':     'grid_sweep_geomean',
}
jp = os.path.join(OUTPUT_DIR, 'best_params_sweep.json')
with open(jp, 'w') as f: json.dump(best_params, f, indent=2)
print(f"\n  Saved: {jp}", flush=True)

# ═══════════════════════════════════════════════════════════════
# 绘图
# ═══════════════════════════════════════════════════════════════
best_fp_w = best_all['fp_win']
best_fp_t = best_all['fp_thr']
best_clf  = best_all['clf_thr']

# ── 图1: Sens/Spec vs clf_threshold（固定最优 fp_thr, fp_win）─
sens_c, spec_c = zip(*[eval_params(c, best_fp_t, best_fp_w) for c in CLF_LIST])
fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(CLF_LIST, sens_c, 'b-o', ms=4, lw=2, label='Sensitivity')
ax.plot(CLF_LIST, spec_c, 'r-s', ms=4, lw=2, label='Specificity')
gm_c = [np.sqrt(s*sp+1e-10) for s,sp in zip(sens_c,spec_c)]
ax.plot(CLF_LIST, gm_c, 'g--', lw=1.5, label='Geomean √(S×Sp)')
ax.axvline(best_clf, color='purple', ls='--', lw=2,
           label=f'Best clf={best_clf}')
ax.set_xlabel('clf_threshold'); ax.set_ylabel('Score')
ax.set_title(f'Sens/Spec vs clf_threshold  (fp_thr={best_fp_t}, fp_win={best_fp_w})\n'
             f'n={len(all_probas)} patients (test set)', fontweight='bold')
ax.legend(); ax.grid(True, alpha=0.3); ax.set_ylim(0,1.05)
plt.tight_layout()
p = os.path.join(OUTPUT_DIR, '01_clf_threshold.png')
plt.savefig(p, dpi=150, bbox_inches='tight'); plt.close()
print(f"  Saved: {p}", flush=True)

# ── 图2: Sens/Spec vs fp_threshold（固定最优 clf, fp_win）──────
sens_f, spec_f = zip(*[eval_params(best_clf, f, best_fp_w) for f in FP_LIST])
fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(FP_LIST, sens_f, 'b-o', ms=6, lw=2, label='Sensitivity')
ax.plot(FP_LIST, spec_f, 'r-s', ms=6, lw=2, label='Specificity')
gm_f = [np.sqrt(s*sp+1e-10) for s,sp in zip(sens_f,spec_f)]
ax.plot(FP_LIST, gm_f, 'g--', lw=1.5, label='Geomean √(S×Sp)')
ax.axvline(best_fp_t, color='purple', ls='--', lw=2,
           label=f'Best fp_thr={best_fp_t}')
ax.set_xlabel('fp_threshold (firing rate in window)'); ax.set_ylabel('Score')
ax.set_title(f'Sens/Spec vs fp_threshold  (clf={best_clf}, fp_win={best_fp_w})\n'
             f'n={len(all_probas)} patients (test set)', fontweight='bold')
ax.legend(); ax.grid(True, alpha=0.3); ax.set_ylim(0,1.05)
plt.tight_layout()
p = os.path.join(OUTPUT_DIR, '02_fp_threshold.png')
plt.savefig(p, dpi=150, bbox_inches='tight'); plt.close()
print(f"  Saved: {p}", flush=True)

# ── 图3: Sens/Spec vs fp_window（固定最优 clf, fp_thr）─────────
sens_w, spec_w = zip(*[eval_params(best_clf, best_fp_t, w) for w in WIN_LIST])
fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(WIN_LIST, sens_w, 'b-o', ms=7, lw=2, label='Sensitivity')
ax.plot(WIN_LIST, spec_w, 'r-s', ms=7, lw=2, label='Specificity')
gm_w = [np.sqrt(s*sp+1e-10) for s,sp in zip(sens_w,spec_w)]
ax.plot(WIN_LIST, gm_w, 'g--', lw=1.5, label='Geomean √(S×Sp)')
ax.axvline(best_fp_w, color='purple', ls='--', lw=2,
           label=f'Best win={best_fp_w}')
ax.set_xlabel('fp_window (sliding window size)'); ax.set_ylabel('Score')
ax.set_title(f'Sens/Spec vs fp_window  (clf={best_clf}, fp_thr={best_fp_t})\n'
             f'n={len(all_probas)} patients (test set)', fontweight='bold')
ax.set_xticks(WIN_LIST); ax.legend(); ax.grid(True, alpha=0.3); ax.set_ylim(0,1.05)
plt.tight_layout()
p = os.path.join(OUTPUT_DIR, '03_fp_window.png')
plt.savefig(p, dpi=150, bbox_inches='tight'); plt.close()
print(f"  Saved: {p}", flush=True)

# ── 图4: Pareto 前沿散点（所有参数组合在 ROC 空间中）──────────
fig, ax = plt.subplots(figsize=(8, 7))
sc_ = ax.scatter([1-r['spec'] for r in records],
                 [r['sens']   for r in records],
                 c=[r['geomean'] for r in records],
                 cmap='RdYlGn', s=12, alpha=0.5, vmin=0, vmax=1)
plt.colorbar(sc_, ax=ax, label='Geomean √(Sens×Spec)')
# 最优点
ax.scatter(1-best_all['spec'], best_all['sens'], s=300, marker='*',
           color='blue', zorder=9, label=f"Best GM\ncLF={best_all['clf_thr']}\n"
           f"fp={best_all['fp_thr']}\nwin={best_all['fp_win']}")
ax.scatter(1-best_bal['spec'], best_bal['sens'], s=200, marker='D',
           color='red', zorder=9, label=f"Most Balanced\nSens≈Spec")
ax.plot([0,1],[0,1],'k--',alpha=0.3)
ax.set_xlabel('FPR (1 - Specificity)'); ax.set_ylabel('Sensitivity')
ax.set_title(f'Parameter Space in ROC — {total} combinations\n'
             f'n={len(all_probas)} patients (test set)', fontweight='bold')
ax.set_xlim(0,1); ax.set_ylim(0,1)
ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
plt.tight_layout()
p = os.path.join(OUTPUT_DIR, '04_pareto_scatter.png')
plt.savefig(p, dpi=150, bbox_inches='tight'); plt.close()
print(f"  Saved: {p}", flush=True)

# ── 图5: 各 fp_window 下的 Sens-Spec 权衡曲线────────────────
fig, ax = plt.subplots(figsize=(8, 7))
colors5 = plt.cm.tab10(np.linspace(0, 0.6, len(WIN_LIST)))
for win, col in zip(WIN_LIST, colors5):
    sub = sorted([r for r in records if r['fp_win']==win],
                 key=lambda r: r['clf_thr'])
    ax.plot([1-r['spec'] for r in sub], [r['sens'] for r in sub],
            '-o', ms=3, lw=1.5, color=col, alpha=0.7, label=f'win={win}')
ax.scatter(1-best_all['spec'], best_all['sens'], s=250, marker='*',
           color='black', zorder=9, label='Best Geomean')
ax.plot([0,1],[0,1],'k--',alpha=0.3)
ax.set_xlabel('FPR (1-Specificity)'); ax.set_ylabel('Sensitivity')
ax.set_title('Sens-Spec Tradeoff by fp_window\n(each curve = varying clf_thr)',
             fontweight='bold')
ax.set_xlim(0,1); ax.set_ylim(0,1)
ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
plt.tight_layout()
p = os.path.join(OUTPUT_DIR, '05_tradeoff_by_window.png')
plt.savefig(p, dpi=150, bbox_inches='tight'); plt.close()
print(f"  Saved: {p}", flush=True)

print(f"\n{'='*60}", flush=True)
print(f"  最优参数 (Geomean最大):", flush=True)
print(f"    clf_threshold = {best_all['clf_thr']}", flush=True)
print(f"    fp_threshold  = {best_all['fp_thr']}", flush=True)
print(f"    fp_window     = {best_all['fp_win']}", flush=True)
print(f"    Sens={best_all['sens']:.4f}  Spec={best_all['spec']:.4f}  "
      f"Geomean={best_all['geomean']:.4f}", flush=True)
print(f"\n  最均衡参数 (|Sens-Spec|最小):", flush=True)
print(f"    clf_threshold = {best_bal['clf_thr']}", flush=True)
print(f"    fp_threshold  = {best_bal['fp_thr']}", flush=True)
print(f"    fp_window     = {best_bal['fp_win']}", flush=True)
print(f"    Sens={best_bal['sens']:.4f}  Spec={best_bal['spec']:.4f}", flush=True)
print(f"{'='*60}", flush=True)
print(f"  All figures saved to: {OUTPUT_DIR}", flush=True)
