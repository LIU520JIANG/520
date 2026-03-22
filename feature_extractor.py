#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
feature_extractor.py - 按电极展开的 EEG 特征提取

核心改进：
  - 不再只使用前 4 个通道
  - 对标准电极列表中的每个电极分别提取特征
  - 若某个电极在当前 EDF 中不存在，则对应特征用 0 填充

每个电极 26 维：
  统计(4) + NSD(8) + 频谱(10) + 小波(4)
总维度 = 23 * 26 = 598
"""
import numpy as np
from scipy import signal
from scipy.stats import skew, kurtosis

import warnings
warnings.filterwarnings("ignore")

try:
    import pywt
    HAS_PYWT = True
except ImportError:
    HAS_PYWT = False

from seizure_config import STANDARD_ELECTRODES


PER_ELECTRODE_DIMS = {
    "stat": 4,
    "nsd": 8,
    "spectral": 10,
    "wavelet": 4,
}
PER_ELECTRODE_TOTAL = sum(PER_ELECTRODE_DIMS.values())
TOTAL_FEATURE_DIMS = len(STANDARD_ELECTRODES) * PER_ELECTRODE_TOTAL


def normalize_channel_name(name):
    return str(name).strip().upper().replace(" ", "")


class FeatureExtractor:
    """按标准电极逐个提取特征"""

    def __init__(self, fs=256):
        self.fs = fs
        self.bands = [(0.5, 4), (4, 8), (8, 13), (13, 30), (30, 50), (50, 70), (70, 90), (90, 128)]

    def extract(self, data, channel_names=None):
        if channel_names is None:
            channel_names = [f"CH{i}" for i in range(data.shape[1])]
        name_to_idx = {normalize_channel_name(ch): i for i, ch in enumerate(channel_names)}

        features = []
        for electrode in STANDARD_ELECTRODES:
            idx = name_to_idx.get(normalize_channel_name(electrode))
            if idx is None or idx >= data.shape[1]:
                features.extend([0.0] * PER_ELECTRODE_TOTAL)
                continue
            ch = data[:, idx]
            features.extend(self._statistical(ch))
            features.extend(self._nsd(ch))
            features.extend(self._spectral(ch))
            features.extend(self._wavelet(ch))

        return np.array(features, dtype=float)

    def _statistical(self, ch):
        return [np.mean(ch), np.std(ch), skew(ch), kurtosis(ch)]

    def _nsd(self, ch):
        freqs, psd = signal.welch(ch, self.fs, nperseg=min(256, len(ch)))
        total = np.sum(psd) + 1e-10
        feats = []
        for lo, hi in self.bands:
            idx = (freqs >= lo) & (freqs <= hi)
            feats.append(np.sum(psd[idx]) / total)
        return feats

    def _spectral(self, ch):
        freqs, psd = signal.welch(ch, self.fs, nperseg=min(256, len(ch)))
        total = np.sum(psd) + 1e-10
        centroid = np.sum(freqs * psd) / total
        bandwidth = np.sqrt(np.sum((freqs - centroid) ** 2 * psd) / total)
        feats = [centroid, bandwidth]
        for lo, hi in self.bands:
            idx = (freqs >= lo) & (freqs <= hi)
            feats.append(np.sum(psd[idx]))
        return feats

    def _wavelet(self, ch):
        if not HAS_PYWT:
            return [0.0] * PER_ELECTRODE_DIMS["wavelet"]
        try:
            coeffs = pywt.wavedec(ch, "db4", level=3)
            return [np.mean(np.abs(c)) for c in coeffs[:4]]
        except Exception:
            return [0.0] * PER_ELECTRODE_DIMS["wavelet"]
