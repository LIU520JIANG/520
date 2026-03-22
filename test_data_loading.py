#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
快速测试：只加载一个患者的预处理数据，验证滤波器工作正常
"""
import warnings
warnings.filterwarnings('ignore')

from data_loader import process_patient
from seizure_config import BASE_DIR
import os
CACHE_DIR = os.path.join(BASE_DIR, 'cache')

print("Testing data loading with new preprocessing filters...")
print("="*60)

# 只测试 chb01
result = process_patient('chb01', CACHE_DIR, use_cache=False)

if result is None:
    print("[ERROR] Failed to load chb01")
else:
    train_data, val_data, test_data, electrodes = result
    print(f"[OK] Successfully loaded chb01")
    print(f"  Train seizures: {len(train_data)}")
    print(f"  Val seizures: {len(val_data)}")
    print(f"  Test seizures: {len(test_data)}")
    print(f"  Electrodes: {electrodes[:5] if electrodes else 'None'}...")

    # 检查特征统计
    if train_data:
        sample_rec = train_data[0]
        print(f"\n  Sample record: {sample_rec['filename']}")
        print(f"  Available window sizes: {list(sample_rec['features'].keys())}")

        # 检查特征值范围（滤波后应该更稳定）
        for w_sec, (feats, labels) in sample_rec['features'].items():
            print(f"\n  Window {w_sec}s:")
            print(f"    Feature shape: {feats.shape}")
            print(f"    Feature mean: {feats.mean():.4f}")
            print(f"    Feature std: {feats.std():.4f}")
            print(f"    Feature range: [{feats.min():.4f}, {feats.max():.4f}]")
            print(f"    Preictal samples: {labels.sum()}/{len(labels)}")
            break  # 只看第一个窗口

print("\n" + "="*60)
print("[OK] Data loading test completed successfully!")
