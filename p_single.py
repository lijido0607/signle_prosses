

import numpy as np
import os

# ------------------------------
# 配置参数
# ------------------------------
num_signals = 100        # 每种信号数量
signal_length = 500      # 每条信号长度（帧数）
save_dir = "generated_signals"

# 创建保存目录
os.makedirs(save_dir, exist_ok=True)

# ------------------------------
# 1. 白噪声信号
# ------------------------------
white_noise_signals = np.random.normal(0, 1, size=(num_signals, signal_length))
np.save(os.path.join(save_dir, "white_noise.npy"), white_noise_signals)

# ------------------------------
# 2. 高斯信道（平稳高斯过程）
# ------------------------------
# 假设AR(1)模型 h[n] = 0.9*h[n-1] + w[n]
def generate_ar1(num, length, phi=0.9, sigma=1.0):
    signals = np.zeros((num, length))
    for i in range(num):
        w = np.random.normal(0, sigma, size=length)
        x = np.zeros(length)
        for t in range(1, length):
            x[t] = phi * x[t-1] + w[t]
        signals[i] = x
    return signals

ar1_signals = generate_ar1(num_signals, signal_length)
np.save(os.path.join(save_dir, "ar1_signals.npy"), ar1_signals)

# ------------------------------
# 3. 瑞利衰落信道
# ------------------------------
# 使用复高斯随机过程生成幅度为瑞利分布
def generate_rayleigh(num, length, sigma=1.0):
    signals = np.zeros((num, length))
    for i in range(num):
        real = np.random.normal(0, sigma, size=length)
        imag = np.random.normal(0, sigma, size=length)
        signals[i] = np.sqrt(real**2 + imag**2)
    return signals

rayleigh_signals = generate_rayleigh(num_signals, signal_length)
np.save(os.path.join(save_dir, "rayleigh_signals.npy"), rayleigh_signals)

# ------------------------------
# 4. 可选：高斯混合信号（用于复杂信道模拟）
# ------------------------------
from sklearn.mixture import GaussianMixture

def generate_gmm(num, length, n_components=2):
    # 每条信号是GMM采样序列
    signals = np.zeros((num, length))
    gmm = GaussianMixture(n_components=n_components)
    # 随机生成一条信号拟合 GMM
    data_sample = np.random.normal(0, 1, size=(1000, 1))
    gmm.fit(data_sample)
    for i in range(num):
        sampled = gmm.sample(length)[0].flatten()
        signals[i] = sampled
    return signals

gmm_signals = generate_gmm(num_signals, signal_length)
np.save(os.path.join(save_dir, "gmm_signals.npy"), gmm_signals)

print(f"信号生成完毕，已保存到目录: {save_dir}")
