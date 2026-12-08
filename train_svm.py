"""
示範：手寫 HOG 特徵 + SVM（sklearn）做手寫數字分類
================================================
資料集：sklearn 內建的 digits（1797 張 8x8 灰階手寫數字，0~9 共 10 類，不需下載）

前處理：用 preprocess.py（skimage.transform.resize）把每張圖 resize 成 224x224。
之後用 8x8 cell、2x2 block：
    28x28 個 cell → 27x27 個 block × (2x2 個 cell × 9 bins) = 26244 維特徵

比較三種特徵：原始像素（8x8 原圖，64 維）、HOG（hard binning）、HOG（soft binning）
"""

import time
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC, SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from hog import hog, hog_dataset, visualize_hog
from preprocess import preprocess_dataset

IMG_SIZE = (224, 224)


def evaluate(name, X_train, X_test, y_train, y_test, clf):
    t0 = time.time()
    clf.fit(X_train, y_train)
    acc = accuracy_score(y_test, clf.predict(X_test))
    print(f"  {name:<28s} 維度 {X_train.shape[1]:>4d}  測試準確率 {acc * 100:6.2f}%  ({time.time() - t0:.2f}s)")
    return clf, acc


def main():
    # ---------- 1. 載入資料 ----------
    digits = load_digits()
    t0 = time.time()
    images = preprocess_dataset(digits.images / 16.0, IMG_SIZE)   # (1797, 224, 224)，像素值 0~1
    print(f"resize 到 {IMG_SIZE} 耗時 {time.time() - t0:.2f}s")
    y = digits.target
    idx_train, idx_test = train_test_split(
        np.arange(len(y)), test_size=0.3, random_state=42, stratify=y)
    print(f"訓練 {len(idx_train)} 張，測試 {len(idx_test)} 張，影像大小 {images.shape[1:]}")

    # ---------- 2. 擷取特徵 ----------
    hog_params = dict(n_bins=9, cell_size=(8, 8), block_size=(2, 2), block_norm="L2-Hys")
    t0 = time.time()
    # 特徵存成 float32 以節省記憶體（1797 x 26244 維）
    X_hard = hog_dataset(images, binning="hard", **hog_params).astype(np.float32)
    X_soft = hog_dataset(images, binning="soft", **hog_params).astype(np.float32)
    # 原始像素基準直接用 8x8 原圖（224x224 的 50176 維像素對線性 SVM 太慢，也不會更好）
    X_raw = (digits.images / 16.0).reshape(len(images), -1)
    print(f"HOG 特徵擷取耗時 {time.time() - t0:.2f}s（兩種 binning 共 {2 * len(images)} 張）\n")

    # ---------- 3. 訓練 & 評估 ----------
    def linear_svm():
        # 線性 SVM 前先標準化，C 是正則化強度（越大越不正則化）
        return make_pipeline(StandardScaler(), LinearSVC(C=0.1, max_iter=20000))

    print("線性 SVM (LinearSVC)：")
    evaluate("原始像素", X_raw[idx_train], X_raw[idx_test], y[idx_train], y[idx_test], linear_svm())
    evaluate("HOG（hard binning）", X_hard[idx_train], X_hard[idx_test], y[idx_train], y[idx_test], linear_svm())
    clf, _ = evaluate("HOG（soft binning）", X_soft[idx_train], X_soft[idx_test], y[idx_train], y[idx_test], linear_svm())

    print("\nRBF 核 SVM (SVC)：")
    evaluate("HOG（soft binning）+ RBF", X_soft[idx_train], X_soft[idx_test], y[idx_train], y[idx_test],
             make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10, gamma="scale")))

    # ---------- 4. 詳細報告（HOG soft + LinearSVC）----------
    y_pred = clf.predict(X_soft[idx_test])
    print("\n分類報告（HOG soft + LinearSVC）：")
    print(classification_report(y[idx_test], y_pred, digits=3))
    print("混淆矩陣（列 = 真實，行 = 預測）：")
    print(confusion_matrix(y[idx_test], y_pred))

    # ---------- 5. 對亮度/對比變化的穩健性 ----------
    # HOG 用的是梯度 + block 正規化，所以把整張圖變暗、降低對比時特徵幾乎不變
    print("\n穩健性測試：把測試影像變成 0.3 * img + 0.5（降低對比、整體變亮）")
    dim = 0.3 * images[idx_test] + 0.5
    X_soft_dim = hog_dataset(dim, binning="soft", **hog_params)
    X_raw_dim = (0.3 * digits.images[idx_test] / 16.0 + 0.5).reshape(len(dim), -1)
    raw_clf = linear_svm().fit(X_raw[idx_train], y[idx_train])
    print(f"  原始像素：{accuracy_score(y[idx_test], raw_clf.predict(X_raw_dim)) * 100:6.2f}%")
    print(f"  HOG     ：{accuracy_score(y[idx_test], clf.predict(X_soft_dim)) * 100:6.2f}%")

    # ---------- 6. 視覺化（若有 matplotlib）----------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 5, figsize=(12, 5))
        for d in range(5):
            img = images[np.where(y == d)[0][0]]
            _, hist = hog(img, binning="soft", return_hist=True, **hog_params)
            axes[0, d].imshow(img, cmap="gray")
            axes[0, d].set_title(f"digit {d}")
            axes[1, d].imshow(visualize_hog(hist, (8, 8)), cmap="gray")  # 28x28 個 cell
            axes[1, d].set_title("HOG")
            for ax in axes[:, d]:
                ax.axis("off")
        plt.tight_layout()
        plt.savefig("hog_visualization.png", dpi=120)
        print("\n已儲存視覺化：hog_visualization.png")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
