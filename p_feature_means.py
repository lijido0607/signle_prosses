import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.svm import SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix
from tslearn.clustering import TimeSeriesKMeans, KShape
from tslearn.preprocessing import TimeSeriesScalerMeanVariance

# ------------------------------
# 配置路径
# ------------------------------
feature_dir = "features"  # 存放时域/频域特征
signal_files = [f for f in os.listdir(feature_dir) if f.endswith("_time_features.npy")]

# ------------------------------
# 实验5：形状序列聚类
# ------------------------------
for file in signal_files:
    # 加载时域特征作为原始序列示例（或者用原始信号）
    signals_time = np.load(os.path.join(feature_dir, file))  # shape: (num_samples, n_features)
    
    # tslearn 要求 shape: (n_samples, ts_length, 1)
    signals_ts = signals_time[:, :, np.newaxis] if signals_time.ndim == 2 else signals_time
    scaler = TimeSeriesScalerMeanVariance()
    signals_scaled = scaler.fit_transform(signals_ts)
    
    # k-Shape 聚类
    n_clusters = 3  # 假设分3类
    kshape = KShape(n_clusters=n_clusters, n_init=3, verbose=True, random_state=42)
    kshape_labels = kshape.fit_predict(signals_scaled)
    
    print(f"[k-Shape] {file} 聚类完成")
    
    # 可视化部分聚类结果
    plt.figure(figsize=(10,6))
    for cluster in range(n_clusters):
        cluster_idx = np.where(kshape_labels == cluster)[0]
        for idx in cluster_idx[:5]:  # 每类展示前5条
            plt.plot(signals_time[idx], alpha=0.6)
    plt.title(f"k-Shape Clustering: {file}")
    plt.xlabel("Feature Index / Time")
    plt.ylabel("Value")
    plt.show()

# ------------------------------
# 实验6：特征聚类与分类
# ------------------------------

# 使用时域 + 频域特征拼接
for file in signal_files:
    base_name = file.replace("_time_features.npy","")
    time_feat = np.load(os.path.join(feature_dir, base_name + "_time_features.npy"))
    freq_feat = np.load(os.path.join(feature_dir, base_name + "_freq_features.npy"))
    
    X = np.hstack([time_feat, freq_feat])
    
    # 标准化
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # ---------- 聚类 ----------
    # K-Means
    kmeans = KMeans(n_clusters=3, random_state=42)
    kmeans_labels = kmeans.fit_predict(X_scaled)
    
    # GMM
    gmm = GaussianMixture(n_components=3, random_state=42)
    gmm_labels = gmm.fit_predict(X_scaled)
    
    # 可视化聚类结果 (PCA降维2D)
    from sklearn.decomposition import PCA
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    
    plt.figure(figsize=(12,5))
    
    plt.subplot(1,2,1)
    sns.scatterplot(x=X_pca[:,0], y=X_pca[:,1], hue=kmeans_labels, palette="Set1")
    plt.title(f"K-Means Clustering: {base_name}")
    
    plt.subplot(1,2,2)
    sns.scatterplot(x=X_pca[:,0], y=X_pca[:,1], hue=gmm_labels, palette="Set2")
    plt.title(f"GMM Clustering: {base_name}")
    
    plt.show()
    
    print(f"[KMeans & GMM] {base_name} 聚类完成")
    
    # ---------- 分类 ----------
    # 这里假设你有标签 y (人为生成或已知)
    # 如果没有标签，可以先跳过分类
    if os.path.exists(os.path.join(feature_dir, base_name + "_labels.npy")):
        y = np.load(os.path.join(feature_dir, base_name + "_labels.npy"))
        
        # SVM
        svm = SVC(kernel='rbf', random_state=42)
        svm.fit(X_scaled, y)
        y_pred_svm = svm.predict(X_scaled)
        acc_svm = accuracy_score(y, y_pred_svm)
        
        # LDA
        lda = LDA()
        lda.fit(X_scaled, y)
        y_pred_lda = lda.predict(X_scaled)
        acc_lda = accuracy_score(y, y_pred_lda)
        
        print(f"SVM Accuracy: {acc_svm:.3f}, LDA Accuracy: {acc_lda:.3f}")
        print("Confusion Matrix (SVM):")
        print(confusion_matrix(y, y_pred_svm))
        print("Confusion Matrix (LDA):")
        print(confusion_matrix(y, y_pred_lda))