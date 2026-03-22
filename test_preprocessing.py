#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
测试预处理滤波器是否正确工作
"""
import numpy as np
from scipy import signal
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# 模拟测试数据
fs = 256  # Hz
t = np.arange(0, 10, 1/fs)  # 10秒数据

# 创建合成信号：0.1Hz慢变 + 10Hz alpha + 50Hz工频噪声 + 高斯噪声
data_clean = (0.5 * np.sin(2 * np.pi * 0.1 * t) +  # 慢变基线
              0.3 * np.sin(2 * np.pi * 10 * t))     # 10Hz alpha
noise_50hz = 0.5 * np.sin(2 * np.pi * 50 * t)       # 50Hz工频
noise_gauss = 0.1 * np.random.randn(len(t))         # 高斯噪声

# 合成原始信号（含噪声）
data_raw = data_clean + noise_50hz + noise_gauss

# 应用滤波器
def apply_filters(data, fs):
    """论文要求的预处理滤波"""
    nyq = fs / 2.0

    # 1. 50Hz 陷波滤波
    notch_freq = 50.0
    notch_width = 2.0
    low_notch = (notch_freq - notch_width) / nyq
    high_notch = (notch_freq + notch_width) / nyq
    low_notch = max(0.01, min(low_notch, 0.99))
    high_notch = max(0.01, min(high_notch, 0.99))

    if low_notch < high_notch:
        try:
            b_notch, a_notch = signal.butter(4, [low_notch, high_notch], btype='bandstop')
            data = signal.filtfilt(b_notch, a_notch, data, axis=0)
        except Exception as e:
            print(f"Notch filter error: {e}")

    # 2. 0.5Hz 高通滤波
    highpass_norm = 0.5 / nyq
    highpass_norm = max(0.001, min(highpass_norm, 0.999))

    try:
        b_hp, a_hp = signal.butter(4, highpass_norm, btype='highpass')
        data = signal.filtfilt(b_hp, a_hp, data, axis=0)
    except Exception as e:
        print(f"Highpass filter error: {e}")

    return data

data_filtered = apply_filters(data_raw, fs)

# 频谱分析对比
fig, axes = plt.subplots(2, 2, figsize=(14, 8))
fig.suptitle('Preprocessing Filter Test', fontsize=14, fontweight='bold')

# 时域对比
ax1 = axes[0, 0]
ax1.plot(t[:1000], data_raw[:1000], label='Raw', alpha=0.7)
ax1.plot(t[:1000], data_filtered[:1000], label='Filtered', alpha=0.7)
ax1.set_xlabel('Time (s)')
ax1.set_ylabel('Amplitude')
ax1.set_title('Time Domain (first 4s)')
ax1.legend()
ax1.grid(True, alpha=0.3)

# 原始信号频谱
ax2 = axes[0, 1]
freqs, psd = signal.welch(data_raw, fs, nperseg=256)
ax2.semilogy(freqs, psd, label='Raw')
ax2.axvline(50, color='r', linestyle='--', label='50Hz notch target')
ax2.axvline(0.5, color='g', linestyle='--', label='0.5Hz highpass')
ax2.set_xlim(0, 100)
ax2.set_xlabel('Frequency (Hz)')
ax2.set_ylabel('PSD')
ax2.set_title('Raw Signal Spectrum')
ax2.legend()
ax2.grid(True, alpha=0.3)

# 滤波后频谱
ax3 = axes[1, 0]
freqs_f, psd_f = signal.welch(data_filtered, fs, nperseg=256)
ax3.semilogy(freqs_f, psd_f, label='Filtered', color='orange')
ax3.axvline(50, color='r', linestyle='--', alpha=0.5)
ax3.axvline(0.5, color='g', linestyle='--', alpha=0.5)
ax3.set_xlim(0, 100)
ax3.set_xlabel('Frequency (Hz)')
ax3.set_ylabel('PSD')
ax3.set_title('Filtered Signal Spectrum')
ax3.legend()
ax3.grid(True, alpha=0.3)

# 50Hz附近对比
ax4 = axes[1, 1]
mask = (freqs >= 45) & (freqs <= 55)
ax4.semilogy(freqs[mask], psd[mask], label='Raw', alpha=0.7)
ax4.semilogy(freqs_f[mask], psd_f[mask], label='Filtered', alpha=0.7)
ax4.axvline(50, color='r', linestyle='--')
ax4.set_xlabel('Frequency (Hz)')
ax4.set_ylabel('PSD')
ax4.set_title('50Hz Region Detail')
ax4.legend()
ax4.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('test_preprocessing.png', dpi=150, bbox_inches='tight')
print("[OK] Filter test figure saved to: test_preprocessing.png")

# 验证滤波效果
power_50hz_raw = np.sum(psd[(freqs >= 48) & (freqs <= 52)])
power_50hz_filt = np.sum(psd_f[(freqs_f >= 48) & (freqs_f <= 52)])
reduction_db = 10 * np.log10(power_50hz_raw / power_50hz_filt) if power_50hz_filt > 0 else 999

print(f"\nFilter Performance:")
print(f"  50Hz power reduction: {reduction_db:.1f} dB")
print(f"  DC/very low freq (<0.5Hz) suppressed: {'Yes' if psd_f[freqs_f < 0.5].sum() < psd[freqs < 0.5].sum() * 0.1 else 'No'}")
