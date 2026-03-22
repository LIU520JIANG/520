#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
postprocessor.py - Firing Power + Refractory 后处理 + 舒适度
"""
import numpy as np
from seizure_config import (FP_THRESHOLD_DEFAULT, FP_WINDOW_DEFAULT,
                             SOP_MIN_DEFAULT, SPH_DEFAULT,
                             STEP_SIZE_SEC, ELECTRODE_LOBES)


class PostProcessor:
    """Firing Power + Refractory 后处理器"""

    def __init__(self, threshold=FP_THRESHOLD_DEFAULT, window_size=FP_WINDOW_DEFAULT,
                 sop=SOP_MIN_DEFAULT, sph=SPH_DEFAULT, step_sec=STEP_SIZE_SEC):
        self.threshold  = threshold
        self.window_size = window_size
        self.refractory_samples = int((sop + sph) * 60 / step_sec)

    def apply_firing_power(self, probabilities):
        """滑动窗口平均概率，超阈值则触发"""
        n      = len(probabilities)
        output = np.zeros(n)
        for i in range(n):
            start    = max(0, i - self.window_size + 1)
            fp       = np.mean(probabilities[start:i+1])
            output[i] = 1 if fp >= self.threshold else 0
        return output

    def apply_refractory(self, predictions):
        """发作预警后强制冷却"""
        n       = len(predictions)
        output  = np.zeros(n)
        cooldown = 0
        for i in range(n):
            if cooldown > 0:
                cooldown -= 1
                continue
            if predictions[i] == 1:
                output[i]  = 1
                cooldown   = self.refractory_samples
        return output

    def process(self, probabilities):
        """完整后处理流程"""
        fp_out = self.apply_firing_power(probabilities)
        return self.apply_refractory(fp_out)


def compute_event_metrics(pred_list, labels_list, step_sec=15):
    """
    事件级指标计算（论文同时报告样本级 + 事件级）

    参数：
        pred_list   : list of 1D int arrays，每个元素对应一条测试记录的预测序列
        labels_list : list of 1D int arrays，对应标签 (0=间期, 1=发作前期)
        step_sec    : 每个样本的秒数（默认 15s）

    返回：
        event_sensitivity : 事件级发作灵敏度 = 检测到的发作数 / 总发作数
        far           : 每小时误报次数
        mean_lead_min : 平均预警提前时间（分钟）— 首次报警距估计发作起始的时间
                        （仅统计检测到的发作；若无检测到，返回0.0）
    """
    n_seizures = 0
    n_detected = 0
    n_fa = 0
    total_interictal_sec = 0
    lead_times = []

    for pred, labels in zip(pred_list, labels_list):
        pred   = np.asarray(pred,   dtype=int)
        labels = np.asarray(labels, dtype=int)

        pre_mask = (labels == 1)
        int_mask = (labels == 0)

        if pre_mask.sum() > 0:
            n_seizures += 1
            preictal_idx = np.where(pre_mask)[0]
            # 估计发作起始：preictal段末尾留5个样本(约1min15s)作为ictal缓冲
            n_ictal_est  = min(5, len(preictal_idx) - 1)
            sz_start_est = preictal_idx[-(n_ictal_est + 1)]
            # 在发作起始前找第一次报警
            first_alarm = None
            for idx in preictal_idx:
                if idx <= sz_start_est and pred[idx] == 1:
                    first_alarm = idx
                    break
            if first_alarm is not None:
                n_detected += 1
                lead_min = (sz_start_est - first_alarm) * step_sec / 60.0
                lead_times.append(lead_min)

        # 误报事件：间期内每个 0→1 跳变计为一次独立误报
        total_interictal_sec += int(int_mask.sum()) * step_sec
        fp_sig = ((pred == 1) & int_mask).astype(int)
        n_fa  += int(np.sum(np.diff(np.concatenate([[0], fp_sig])) == 1))

    event_sensitivity = n_detected / max(n_seizures, 1e-9)
    far = n_fa / max(total_interictal_sec / 3600.0, 1e-9)
    mean_lead_min = float(np.mean(lead_times)) if lead_times else 0.0
    return float(event_sensitivity), float(far), mean_lead_min


def compute_comfort(selected_electrodes):
    """计算患者舒适度 (0~1)"""
    if not selected_electrodes:
        return 0.0

    lobes        = {ELECTRODE_LOBES.get(e, 'unknown') for e in selected_electrodes}
    n_lobes      = len(lobes)
    n_electrodes = len(selected_electrodes)

    if n_electrodes < 3:
        electrode_penalty = 0.5
    elif n_electrodes <= 8:
        electrode_penalty = 0.0
    else:
        electrode_penalty = (n_electrodes - 8) * 0.05

    lobe_penalty = n_lobes / 5.0
    return float(np.clip(1.0 - lobe_penalty - electrode_penalty, 0, 1))
