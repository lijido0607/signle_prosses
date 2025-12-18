import numpy as np
import os
import pandas as pd
from scipy.stats import skew, kurtosis
from scipy.signal import welch

# ------------------------------
# 配置参数
# ------------------------------
signal_dir = "generated_signals"
save_dir = "features"
os.makedirs(save_dir, exist_ok=True)

# 获取信号文件列表
signal_files = [f for f in os.listdir(signal_dir) if f.endswith(".npy")]

# ------------------------------
# 特征提取函数
# ------------------------------

def extract_time_features(signal):
    """时域特征：均值、方差、偏度、峰度、自相关前两个滞后"""
    features = []
    mean_val = np.mean(signal)
    var_val = np.var(signal)
    skew_val = skew(signal)
    kurt_val = kurtosis(signal)
    # 自相关
    acf_1 = np.corrcoef(signal[:-1], signal[1:])[0,1]
    acf_2 = np.corrcoef(signal[:-2], signal[2:])[0,1]
    features.extend([mean_val, var_val, skew_val, kurt_val, acf_1, acf_2])
    return features

def extract_freq_features(signal, fs=1.0, nperseg=128):
    """频域特征：功率谱密度 (PSD) 的统计特性"""
    f, Pxx = welch(signal, fs=fs, nperseg=nperseg)
    # PSD 统计特征
    psd_mean = np.mean(Pxx)
    psd_var = np.var(Pxx)
    psd_skew = skew(Pxx)
    psd_kurt = kurtosis(Pxx)
    psd_max = np.max(Pxx)
    psd_min = np.min(Pxx)
    return [psd_mean, psd_var, psd_skew, psd_kurt, psd_max, psd_min]

# ------------------------------
# 循环处理每类信号
# ------------------------------
for file in signal_files:
    signal_path = os.path.join(signal_dir, file)
    signals = np.load(signal_path)
    
    time_features_list = []
    freq_features_list = []

    for sig in signals:
        # 时域特征
        t_feat = extract_time_features(sig)
        time_features_list.append(t_feat)
        # 频域特征
        f_feat = extract_freq_features(sig)
        freq_features_list.append(f_feat)
    
    time_features_array = np.array(time_features_list)
    freq_features_array = np.array(freq_features_list)

    # 保存为 npy 文件
    np.save(os.path.join(save_dir, file.replace(".npy", "_time_features.npy")), time_features_array)
    np.save(os.path.join(save_dir, file.replace(".npy", "_freq_features.npy")), freq_features_array)

    # 保存为 CSV 文件（可选，方便查看）
    time_df = pd.DataFrame(time_features_array, columns=['mean','var','skew','kurt','acf1','acf2'])
    freq_df = pd.DataFrame(freq_features_array, columns=['psd_mean','psd_var','psd_skew','psd_kurt','psd_max','psd_min'])
    time_df.to_csv(os.path.join(save_dir, file.replace(".npy", "_time_features.csv")), index=False)
    freq_df.to_csv(os.path.join(save_dir, file.replace(".npy", "_freq_features.csv")), index=False)

    print(f"[完成] {file} 的时域 & 频域特征提取")

print("所有信号特征提取完成！")