import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import welch
from scipy.stats import skew, kurtosis

# 加载信号
white_noise = np.load("generated_signals/white_noise.npy")
ar1 = np.load("generated_signals/ar1_signals.npy")
rayleigh = np.load("generated_signals/rayleigh_signals.npy")

# 画前5条信号
num_plot = 5
plt.figure(figsize=(15, 8))

for i in range(num_plot):
    plt.subplot(3, 1, 1)
    plt.plot(white_noise[i], label=f'Signal {i+1}')
    plt.title("White Noise (Time Domain)")
    plt.xlabel("Sample Index")
    plt.ylabel("Amplitude")
    plt.grid(True)

for i in range(num_plot):
    plt.subplot(3, 1, 2)
    plt.plot(ar1[i], label=f'Signal {i+1}')
    plt.title("AR(1) Signal (Time Domain)")
    plt.xlabel("Sample Index")
    plt.ylabel("Amplitude")
    plt.grid(True)

for i in range(num_plot):
    plt.subplot(3, 1, 3)
    plt.plot(rayleigh[i], label=f'Signal {i+1}')
    plt.title("Rayleigh Signal (Time Domain)")
    plt.xlabel("Sample Index")
    plt.ylabel("Amplitude")
    plt.grid(True)

plt.tight_layout()
plt.show()
# plot PSD of first AR(1) signal
signal = ar1[0]  # 取第一条 AR(1) 信号
fs = 1.0  # 假设采样率为 1 Hz

f, Pxx = welch(signal, fs=fs, nperseg=128)

plt.figure(figsize=(8,4))
plt.semilogy(f, Pxx)
plt.title("AR(1) Signal Power Spectral Density")
plt.xlabel("Frequency [Hz]")
plt.ylabel("PSD")
plt.grid(True)
plt.show()
# 计算并打印统计特性
signal = rayleigh[0]

mean_val = np.mean(signal)
var_val = np.var(signal)
skew_val = skew(signal)
kurt_val = kurtosis(signal)

print(f"Mean: {mean_val:.3f}")
print(f"Variance: {var_val:.3f}")
print(f"Skewness: {skew_val:.3f}")
print(f"Kurtosis: {kurt_val:.3f}")
