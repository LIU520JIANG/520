#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
seizure_config.py - 所有常量与发作记录
"""
import os

# ========== 路径 ==========
DATASET_PATH = r"C:\Program Files\project\liu\Data\chb-mit-scalp-eeg-database-1.0.0\chb-mit-scalp-eeg-database-1.0.0"
BASE_DIR     = r"C:\Program Files\project\liu\02-我的代码\模块化实验代码"

# ========== EEG参数 ==========
SAMPLING_RATE   = 256
WINDOW_SIZE_SEC = 30
STEP_SIZE_SEC   = 15
N_FEATURES      = 96

# ========== NSGA-II 参数 ==========
# 快速测试模式：POP=40, GEN=20（论文正式跑时改回 POP=80, GEN=50）
POP_SIZE       = 40
N_GENERATIONS  = 20
CROSSOVER_RATE = 0.9
MUTATION_RATE  = 0.02

# ========== 后处理默认参数 ==========
FP_THRESHOLD_DEFAULT = 0.3
FP_WINDOW_DEFAULT    = 2
SOP_MIN_DEFAULT      = 5    # 分钟
SPH_DEFAULT          = 3    # 分钟

# ========== 分类阈值 ==========
CLASSIFICATION_THRESHOLD = 0.35

# ========== 电极定义 ==========
STANDARD_ELECTRODES = [
    'FP1-F7','F7-T7','T7-P7','P7-O1',
    'FP1-F3','F3-C3','C3-P3','P3-O1',
    'FP2-F4','F4-C4','C4-P4','P4-O2',
    'FP2-F8','F8-T8','T8-P8','P8-O2',
    'FZ-CZ','CZ-PZ','P7-T7','T7-FT9',
    'FT9-FT10','FT10-T8'
]

ELECTRODE_LOBES = {
    'FP1-F7':'frontal','F7-T7':'temporal','T7-P7':'temporal','P7-O1':'parietal',
    'FP1-F3':'frontal','F3-C3':'frontal','C3-P3':'central','P3-O1':'parietal',
    'FP2-F4':'frontal','F4-C4':'frontal','C4-P4':'central','P4-O2':'parietal',
    'FP2-F8':'frontal','F8-T8':'temporal','T8-P8':'temporal','P8-O2':'parietal',
    'FZ-CZ':'central','CZ-PZ':'central','P7-T7':'temporal','T7-FT9':'temporal',
    'FT9-FT10':'temporal','FT10-T8':'temporal'
}

# ========== 患者列表 ==========
PATIENTS = [
    'chb01','chb02','chb03','chb04','chb05','chb06',
    'chb07','chb08','chb09','chb10','chb11','chb12',
    'chb14','chb15','chb17','chb18','chb19','chb20',
    'chb21','chb22','chb23','chb24'
]

# ========== 发作记录 ==========
SEIZURE_RECORDS = {
    'chb01': [('chb01_03.edf',2996,3036),('chb01_04.edf',1467,1494),
              ('chb01_15.edf',1732,1772),('chb01_16.edf',1015,1066),
              ('chb01_18.edf',1720,1810),('chb01_21.edf',327,420),
              ('chb01_26.edf',1862,1963)],
    'chb02': [('chb02_16.edf',130,212),('chb02_16.edf',2972,3053),
              ('chb02_19.edf',3369,3458)],
    'chb03': [('chb03_01.edf',362,414),('chb03_02.edf',731,796),
              ('chb03_03.edf',432,501),('chb03_04.edf',216,278),
              ('chb03_34.edf',1982,2029),('chb03_35.edf',2592,2656),
              ('chb03_36.edf',1725,1778)],
    'chb04': [('chb04_05.edf',7804,7853),('chb04_08.edf',6446,6537),
              ('chb04_28.edf',1679,1781),('chb04_29.edf',3787,3881)],
    'chb05': [('chb05_06.edf',417,532),('chb05_13.edf',1086,1196),
              ('chb05_16.edf',2317,2417),('chb05_17.edf',2451,2571),
              ('chb05_22.edf',2348,2465)],
    'chb06': [('chb06_01.edf',1724,1738),('chb06_04.edf',327,347),
              ('chb06_09.edf',2745,2764),('chb06_10.edf',2990,3009),
              ('chb06_13.edf',2389,2411),('chb06_18.edf',2078,2096),
              ('chb06_24.edf',2228,2248)],
    'chb07': [('chb07_03.edf',492,536),('chb07_05.edf',1088,1126),
              ('chb07_06.edf',1428,1476)],
    'chb08': [('chb08_02.edf',2670,2700),('chb08_05.edf',2854,2877),
              ('chb08_10.edf',2985,3009),('chb08_11.edf',2680,2715),
              ('chb08_13.edf',2167,2187),('chb08_20.edf',1725,1757)],
    'chb09': [('chb09_06.edf',2993,3027),('chb09_08.edf',2997,3031),
              ('chb09_19.edf',3134,3161),('chb09_19.edf',3746,3772)],
    'chb10': [('chb10_12.edf',2983,3031),('chb10_20.edf',2967,3010),
              ('chb10_27.edf',2831,2871),('chb10_30.edf',2899,2941),
              ('chb10_31.edf',2623,2662),('chb10_38.edf',1726,1777),
              ('chb10_89.edf',2553,2593)],
    'chb11': [('chb11_82.edf',1885,1902),('chb11_82.edf',2985,3013),
              ('chb11_92.edf',2684,2722),('chb11_99.edf',1214,1233)],
    'chb12': [('chb12_06.edf',1665,1723),('chb12_08.edf',608,682),
              ('chb12_10.edf',251,311),('chb12_23.edf',688,756),
              ('chb12_27.edf',1253,1311),('chb12_29.edf',2274,2339),
              ('chb12_42.edf',694,754)],
    'chb14': [('chb14_03.edf',2794,2824),('chb14_04.edf',2748,2781),
              ('chb14_06.edf',1914,1945),('chb14_11.edf',326,366),
              ('chb14_17.edf',352,390)],
    'chb15': [('chb15_06.edf',2720,2764),('chb15_10.edf',1086,1132),
              ('chb15_15.edf',1643,1690),('chb15_17.edf',1506,1542),
              ('chb15_20.edf',1577,1623)],
    'chb17': [('chb17a_03.edf',2881,2912),('chb17b_03.edf',888,923),
              ('chb17c_03.edf',312,360)],
    'chb18': [('chb18_29.edf',1465,1521),('chb18_30.edf',3017,3071),
              ('chb18_31.edf',3176,3228),('chb18_32.edf',2943,2997),
              ('chb18_35.edf',1840,1901),('chb18_36.edf',1929,1986)],
    'chb19': [('chb19_28.edf',2994,3028),('chb19_29.edf',2960,2994),
              ('chb19_30.edf',3082,3116)],
    'chb20': [('chb20_12.edf',94,126),('chb20_13.edf',414,449),
              ('chb20_14.edf',208,244),('chb20_15.edf',2222,2259)],
    'chb21': [('chb21_19.edf',1288,1336),('chb21_20.edf',2160,2206),
              ('chb21_21.edf',1186,1233),('chb21_22.edf',2590,2640)],
    'chb22': [('chb22_20.edf',2647,2697),('chb22_25.edf',96,135),
              ('chb22_38.edf',1986,2026)],
    'chb23': [('chb23_06.edf',3286,3338),('chb23_08.edf',2986,3034),
              ('chb23_09.edf',3031,3077),('chb23_10.edf',2891,2941)],
    'chb24': [('chb24_01.edf',719,774),('chb24_03.edf',2627,2674),
              ('chb24_04.edf',3020,3068),('chb24_06.edf',2988,3036),
              ('chb24_07.edf',2965,3011),('chb24_09.edf',3193,3241),
              ('chb24_11.edf',3257,3307),('chb24_13.edf',3278,3326),
              ('chb24_14.edf',2973,3021),('chb24_15.edf',3085,3132),
              ('chb24_17.edf',1260,1309)],
}
