import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.svm import SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.metrics import accuracy_score

# ------------------------------
# 配置路径
# ------------------------------
feature_dir = "features"  # 存放特征
feature_files = [f.replace("_time_features.npy","") for f in os.listdir(feature_dir) if f.endswith("_time_features.npy")]

# ------------------------------
# 选择对比的特征组合
# ------------------------------
feature_types = {
    "Time": "_time_features.npy",
    "Frequency": "_freq_features.npy",
    "All": None  # 拼接时域 + 频域特征
}

# ------------------------------
# 循环分析每类信号
# ------------------------------
for base_name in feature_files:
    print(f"\n===== 分析 {base_name} =====")

    # 加载时域与频域特征
    time_feat = np.load(os.path.join(feature_dir, base_name + "_time_features.npy"))
    freq_feat = np.load(os.path.join(feature_dir, base_name + "_freq_features.npy"))

    # 如果有参数域特征，也可以加载，例如 AR 系数
    # param_feat = np.load(os.path.join(feature_dir, base_name + "_param_features.npy"))
    
    features_dict = {
        "Time": time_feat,
        "Frequency": freq_feat,
        "All": np.hstack([time_feat, freq_feat])  # 可以加入 param_feat
    }

    # 如果有标签文件
    label_path = os.path.join(feature_dir, base_name + "_labels.npy")
    y = np.load(label_path) if os.path.exists(label_path) else None

    for feat_name, X in features_dict.items():
        # 标准化
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # ---------- 聚类分析 ----------
        kmeans = KMeans(n_clusters=3, random_state=42)
        kmeans_labels = kmeans.fit_predict(X_scaled)

        gmm = GaussianMixture(n_components=3, random_state=42)
        gmm_labels = gmm.fit_predict(X_scaled)

        # ---------- PCA 可视化 ----------
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_scaled)

        plt.figure(figsize=(12,5))
        plt.subplot(1,2,1)
        sns.scatterplot(x=X_pca[:,0], y=X_pca[:,1], hue=kmeans_labels, palette="Set1", legend="full")
        plt.title(f"{base_name} - KMeans - {feat_name} Features")
        plt.xlabel("PCA1")
        plt.ylabel("PCA2")

        plt.subplot(1,2,2)
        sns.scatterplot(x=X_pca[:,0], y=X_pca[:,1], hue=gmm_labels, palette="Set2", legend="full")
        plt.title(f"{base_name} - GMM - {feat_name} Features")
        plt.xlabel("PCA1")
        plt.ylabel("PCA2")
        plt.show()

        # ---------- 分类分析（有标签时） ----------
        if y is not None:
            # SVM
            svm = SVC(kernel='rbf', random_state=42)
            svm.fit(X_scaled, y)
            y_pred_svm = svm.predict(X_scaled)

            # LDA
            lda = LDA()
            lda.fit(X_scaled, y)
            y_pred_lda = lda.predict(X_scaled)

            print(f"[{feat_name}] SVM Accuracy: {accuracy_score(y, y_pred_svm):.3f}, LDA Accuracy: {accuracy_score(y, y_pred_lda):.3f}")