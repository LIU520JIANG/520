#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run_exp4_no_post.py
实验4：消融实验 - Random Forest，无后处理
目的：验证后处理对敏感度的影响
"""
import os, json, time, warnings
import numpy as np
from datetime import datetime
warnings.filterwarnings('ignore')

from seizure_config      import BASE_DIR, PATIENTS, CLASSIFICATION_THRESHOLD
from data_loader         import process_patient
from nsga2               import NSGA2Optimizer
from evaluator           import EvaluatorNoPost, BaseEvaluator, _pick_window, _select_features
from visualizer          import save_all
from interpretability    import run_interpretability
from postprocessor       import compute_event_metrics, compute_comfort
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble      import RandomForestClassifier
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics       import roc_auc_score

OUTPUT_DIR  = os.path.join(BASE_DIR, "results", "exp4_no_post_calibrated")
CACHE_DIR   = os.path.join(BASE_DIR, "cache")
FIG_DIR     = os.path.join(OUTPUT_DIR, "figures")
INTERP_DIR  = os.path.join(OUTPUT_DIR, "interpretability")
RF_RESULTS  = os.path.join(BASE_DIR, "results", "exp3_rf_calibrated", "results.json")
for d in [OUTPUT_DIR, CACHE_DIR, FIG_DIR, INTERP_DIR]:
    os.makedirs(d, exist_ok=True)


def run_patient(pid):
    result = process_patient(pid, CACHE_DIR)
    if result is None: return None
    train_data, val_data, test_data, _ = result
    print(f"  Train:{len(train_data)} Val:{len(val_data)} Test:{len(test_data)}")

    evaluator = EvaluatorNoPost(train_data, val_data)
    optimizer = NSGA2Optimizer()
    pareto, history = optimizer.evolve(evaluator.evaluate)

    valid = [ind for ind in pareto if not (ind.fitness[0]>=0.99 and ind.fitness[1]>=0.99)]
    if not valid: valid = pareto
    best = max(valid, key=lambda ind: (1-ind.fitness[0])*0.6
                                     +(1-ind.fitness[1])*0.25
                                     +(1-ind.fitness[2])*0.15)

    decoded = best.decode()

    # ---- 验证集校准每患者分类阈值（与 exp3 保持一致） ----
    MIN_SPEC = 0.5
    ev_cal = BaseEvaluator(train_data, val_data)
    X_tr_cal, y_tr_cal = ev_cal.get_features(train_data, decoded)
    X_val_cal, y_val_cal = ev_cal.get_features(val_data, decoded)
    patient_clf_thr = CLASSIFICATION_THRESHOLD  # 默认值
    if len(X_tr_cal) > 0 and len(X_val_cal) > 0:
        sc_cal = StandardScaler()
        X_tr_cal_s = sc_cal.fit_transform(X_tr_cal)
        X_val_cal_s = sc_cal.transform(X_val_cal)
        wts_cal = compute_class_weight('balanced', classes=np.unique(y_tr_cal), y=y_tr_cal)
        cw_cal = {int(c): w for c, w in zip(np.unique(y_tr_cal), wts_cal)}
        clf_cal = RandomForestClassifier(n_estimators=100, max_depth=10,
                                         min_samples_split=5, min_samples_leaf=2,
                                         class_weight=cw_cal, random_state=42, n_jobs=-1)
        clf_cal.fit(X_tr_cal_s, y_tr_cal)
        val_proba = clf_cal.predict_proba(X_val_cal_s)[:, 1]
        best_j, best_thr = -1.0, CLASSIFICATION_THRESHOLD
        for thr in np.arange(0.20, 0.81, 0.05):
            vp = (val_proba >= thr).astype(int)
            vtp = np.sum((vp==1)&(y_val_cal==1)); vfn = np.sum((vp==0)&(y_val_cal==1))
            vtn = np.sum((vp==0)&(y_val_cal==0)); vfp = np.sum((vp==1)&(y_val_cal==0))
            v_sens = vtp/(vtp+vfn+1e-10); v_spec = vtn/(vtn+vfp+1e-10)
            j = v_sens + v_spec - 1.0
            if v_spec >= MIN_SPEC and j > best_j:
                best_j, best_thr = j, thr
        patient_clf_thr = best_thr
        print(f"  [Calibration] clf_thr: {CLASSIFICATION_THRESHOLD:.4f} → {patient_clf_thr:.4f}")

    # ---- 用 train+val 全量训练，在测试集上评估（无后处理） ----
    ev_base = BaseEvaluator(train_data+val_data, test_data)
    X_tr_ev, y_tr_ev = ev_base.get_features(train_data+val_data, decoded)
    X_te_ev, y_te_ev = ev_base.get_features(test_data, decoded)
    sc_ev = StandardScaler()
    X_tr_ev_s = sc_ev.fit_transform(X_tr_ev)
    X_te_ev_s = sc_ev.transform(X_te_ev)
    wts_ev = compute_class_weight('balanced', classes=np.unique(y_tr_ev), y=y_tr_ev)
    cw_ev = {int(c): w for c, w in zip(np.unique(y_tr_ev), wts_ev)}
    clf_ev = RandomForestClassifier(n_estimators=100, max_depth=10,
                                     min_samples_split=5, min_samples_leaf=2,
                                     class_weight=cw_ev, random_state=42, n_jobs=-1)
    clf_ev.fit(X_tr_ev_s, y_tr_ev)
    proba_te = clf_ev.predict_proba(X_te_ev_s)[:, 1]
    pred_te = (proba_te >= patient_clf_thr).astype(int)
    tp = np.sum((pred_te==1)&(y_te_ev==1)); fn = np.sum((pred_te==0)&(y_te_ev==1))
    tn = np.sum((pred_te==0)&(y_te_ev==0)); fp = np.sum((pred_te==1)&(y_te_ev==0))
    sens = tp/(tp+fn+1e-10); spec = tn/(tn+fp+1e-10)
    comf = compute_comfort([hf['electrode'] for hf in decoded['hyper_features']])
    try:    auc = roc_auc_score(y_te_ev, proba_te)
    except: auc = 0.5

    # ---- 事件级指标 ----
    w_sec = _pick_window(decoded)
    pred_per_rec, labels_per_rec = [], []
    for rec in test_data:
        for w in [w_sec, 30, 20, 40, 10]:
            if w in rec['features']:
                X_rec, y_rec = rec['features'][w]
                X_rec_s = sc_ev.transform(_select_features(X_rec, decoded))
                p_rec = clf_ev.predict_proba(X_rec_s)[:, 1]
                pred_r = (p_rec >= patient_clf_thr).astype(int)
                pred_per_rec.append(pred_r); labels_per_rec.append(y_rec)
                break
    event_far, event_lead = compute_event_metrics(pred_per_rec, labels_per_rec)

    print(f"  Sens:{sens:.4f} Spec:{spec:.4f} Comf:{comf:.4f} AUC:{auc:.4f}")
    print(f"  EventFAR:{event_far:.2f}/h LeadTime:{event_lead:.1f}min")

    test_results = {'sensitivity':sens, 'specificity':spec, 'comfort':comf, 'auc':auc,
                    'event_far':event_far, 'event_lead':event_lead}

    # ---- 可解释性分析 ----
    print(f"\n  Running interpretability analysis...")
    run_interpretability(pid, best, test_results,
                          train_data+val_data, test_data, INTERP_DIR)

    return {'patient_id': pid, 'history': history,
            'test_results': test_results}


def main():
    print("="*60)
    print("Exp4 Ablation: RF No Postprocess")
    print("="*60)
    run_pids = [p for p in PATIENTS[:6] if p != 'chb02'][:5]
    results = []
    for i, pid in enumerate(run_pids):
        print(f"\n[{i+1}/{len(run_pids)}] {pid}")
        t0 = time.time()
        r  = run_patient(pid)
        results.append(r)
        print(f"  ({time.time()-t0:.1f}s)")

    valid = [r for r in results if r]
    if valid:
        save_all(valid, FIG_DIR,
                 title_evo='Exp4 No-Post Evolution',
                 title_cmp='Exp4 No-Post vs Paper',
                 rf_results_path=RF_RESULTS)
        with open(os.path.join(OUTPUT_DIR, 'results.json'), 'w') as f:
            json.dump({'timestamp': datetime.now().isoformat(),
                       'experiment': 'no_postprocess_ablation',
                       'results': [{'patient_id': r['patient_id'],
                                    'test_results': r['test_results']}
                                   for r in valid]}, f, indent=2)
        print("\nSummary:")
        paper_ref = {'sensitivity':0.697,'specificity':0.782,'comfort':0.805,'auc':0.750}
        for m in ['sensitivity','specificity','comfort','auc','event_far','event_lead']:
            v = np.mean([r['test_results'].get(m, 0) for r in valid])
            if m in paper_ref:
                print(f"  {m:<15} ours:{v:.4f}  paper:{paper_ref[m]:.4f}  diff:{v-paper_ref[m]:+.4f}")
            else:
                print(f"  {m:<15} ours:{v:.4f}")

    print(f"\n[OK] Interpretability figures saved to: {INTERP_DIR}")

if __name__ == '__main__':
    main()
