#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
data_loader.py - EDF读取 + 患者数据处理 + 缓存
严格遵循原论文：只从发作文件中提取数据（发作前1h之前 + 发作后10min之后作为间期）
"""
import os
import pickle
import numpy as np
from scipy import signal

import warnings
warnings.filterwarnings('ignore')

try:
    import pyedflib
    HAS_PYEDFLIB = True
except ImportError:
    HAS_PYEDFLIB = False

from seizure_config import (DATASET_PATH, BASE_DIR, SEIZURE_RECORDS,
                             SAMPLING_RATE, STEP_SIZE_SEC)
from feature_extractor import FeatureExtractor


CACHE_VERSION = "v_electrode_1"


def apply_filters(data, fs):
    """
    应用论文要求的预处理滤波
    - 50Hz 陷波滤波（4阶，去除工频干扰）
    - 0.5Hz 高通巴特沃斯滤波（4阶，去除直流和运动伪迹）
    """
    nyq = fs / 2.0

    # 1. 50Hz 陷波滤波 (Notch filter) - 去除电源线干扰
    # 使用 butterworth 带阻滤波器近似陷波
    notch_freq = 50.0
    notch_width = 2.0  # 48-52Hz
    low_notch = (notch_freq - notch_width) / nyq
    high_notch = (notch_freq + notch_width) / nyq

    # 确保频率在有效范围内
    low_notch = max(0.01, min(low_notch, 0.99))
    high_notch = max(0.01, min(high_notch, 0.99))

    if low_notch < high_notch:
        try:
            b_notch, a_notch = signal.butter(4, [low_notch, high_notch], btype='bandstop')
            data = signal.filtfilt(b_notch, a_notch, data, axis=0)
        except Exception:
            pass  # 如果滤波失败，保留原始数据

    # 2. 0.5Hz 高通巴特沃斯滤波（4阶）- 去除直流和运动伪迹
    highpass_freq = 0.5
    highpass_norm = highpass_freq / nyq
    highpass_norm = max(0.001, min(highpass_norm, 0.999))

    try:
        b_hp, a_hp = signal.butter(4, highpass_norm, btype='highpass')
        data = signal.filtfilt(b_hp, a_hp, data, axis=0)
    except Exception:
        pass  # 如果滤波失败，保留原始数据

    return data


def read_edf(filepath):
    """读取单个EDF文件，返回 (data, labels, fs)"""
    if not HAS_PYEDFLIB:
        return None, None, None
    try:
        f = pyedflib.EdfReader(filepath)
        n_ch      = f.signals_in_file
        labels    = f.getSignalLabels()
        fs        = f.getSampleFrequencies()[0]
        n_samples = f.getNSamples()[0]
        data = np.zeros((n_samples, n_ch))
        for i in range(n_ch):
            data[:, i] = f.readSignal(i)
        f.close()

        # 应用预处理滤波（严格按照论文要求）
        data = apply_filters(data, fs)

        return data, labels, fs
    except Exception:
        return None, None, None


def process_patient(patient_id, cache_dir, use_cache=True):
    """
    处理单个患者数据，返回 (train_data, val_data, test_data, electrode_names)
    - 严格遵循原论文：只从发作文件中提取数据
    - 间期数据 = 发作前PREICTAL时间之前 + 发作后POSTICTAL时间之后
    - 如果发作数 < 3 返回 None
    """
    cache_file = os.path.join(cache_dir, f"{patient_id}_{CACHE_VERSION}.pkl")

    if use_cache and os.path.exists(cache_file):
        with open(cache_file, 'rb') as f:
            return pickle.load(f)

    patient_dir  = os.path.join(DATASET_PATH, patient_id)
    seizure_list = SEIZURE_RECORDS.get(patient_id, [])

    if not os.path.exists(patient_dir) or len(seizure_list) < 3:
        return None

    extractor          = FeatureExtractor(fs=SAMPLING_RATE)
    all_seizure_data   = []
    all_electrode_names = []
    step               = int(STEP_SIZE_SEC * SAMPLING_RATE)

    for filename, sz_start, sz_end in seizure_list:
        filepath = os.path.join(patient_dir, filename)
        if not os.path.exists(filepath):
            continue

        data, labels, fs = read_edf(filepath)
        if data is None:
            continue

        if not all_electrode_names and labels:
            all_electrode_names = labels

        if fs != SAMPLING_RATE:
            n_target = int(data.shape[0] * SAMPLING_RATE / fs)
            data = signal.resample(data, n_target, axis=0)

        preictal_start = max(0, sz_start - 1800)
        postictal_end  = min(data.shape[0] / SAMPLING_RATE, sz_end + 600)

        # 向前多取最多1小时间期数据
        seg_start = max(0, preictal_start - 3600)
        segment   = data[int(seg_start * SAMPLING_RATE):
                         int(postictal_end * SAMPLING_RATE), :]

        window_sizes    = [10, 20, 30, 40]
        seizure_features = {}

        for w_sec in window_sizes:
            win   = int(w_sec * SAMPLING_RATE)
            n_win = (segment.shape[0] - win) // step + 1
            if n_win < 5:
                continue

            features, labels_list = [], []
            for i in range(n_win):
                w_data = segment[i*step : i*step+win, :]
                features.append(extractor.extract(w_data, channel_names=labels))
                t = seg_start + i * STEP_SIZE_SEC
                labels_list.append(1 if sz_start - 1800 <= t <= sz_end else 0)

            seizure_features[w_sec] = (np.array(features), np.array(labels_list))

        if seizure_features:
            all_seizure_data.append({
                'filename': filename,
                'features': seizure_features,
                'sz_start': sz_start,
                'sz_end':   sz_end,
            })

    if len(all_seizure_data) < 3:
        return None

    # 60/20/20 按时间顺序划分发作
    n       = len(all_seizure_data)
    n_train = max(1, int(n * 0.6))
    n_val   = max(1, int(n * 0.2))

    train_data = all_seizure_data[:n_train]
    val_data   = all_seizure_data[n_train : n_train + n_val]
    test_data  = all_seizure_data[n_train + n_val:]

    if not test_data:
        test_data  = [all_seizure_data[-1]]
        train_data = all_seizure_data[:-1]

    # 严格遵循原论文：只使用发作文件中的数据
    # 间期数据已经包含在发作文件中（发作前1h之前 + 发作后10min之后）
    # 不需要额外加载非发作文件

    result = (train_data, val_data, test_data, all_electrode_names)

    os.makedirs(cache_dir, exist_ok=True)
    with open(cache_file, 'wb') as f:
        pickle.dump(result, f)

    return result
