# 手寫 HOG + SVM

| 檔案 | 內容 |
|---|---|
| `preprocess.py` | 前處理：用 `skimage.transform.resize` 把影像 resize 成 224x224 |
| `hog.py` | 只用 NumPy 實作的 HOG：梯度 → cell 方向直方圖（hard / soft binning）→ block 正規化（L1 / L1-sqrt / L2 / L2-Hys）→ 特徵向量，另含簡單視覺化 |
| `verify_hog.py` | 與 `skimage.feature.hog` 逐值比對（skimage 只用來對答案） |
| `train_svm.py` | sklearn digits 資料集上，用手寫 HOG 特徵 + sklearn SVM 訓練與評估 |

## 執行
```bash
pip install numpy scikit-learn scikit-image matplotlib
python verify_hog.py   # 驗證正確性
python train_svm.py    # 訓練 SVM
```

## 用法
```python
from hog import hog
feat = hog(img, n_bins=9, cell_size=(8, 8), block_size=(2, 2),
           block_norm="L2-Hys", binning="soft")   # 64x128 影像 → 3780 維
```

## 結果（digits resize 到 224x224，26244 維 HOG，測試集 540 張）
| 特徵 | 分類器 | 準確率 |
|---|---|---|
| 原始像素（8x8 原圖）64 維 | LinearSVC | 96.11% |
| HOG hard binning | LinearSVC | 96.48% |
| HOG soft binning | LinearSVC | 96.11% |
| HOG soft binning | RBF SVC | 97.96% |

測試影像改成 `0.3*img + 0.5`（低對比、變亮）後：原始像素掉到 10%，HOG 維持 96.11%。
整支 train_svm.py 約需 5 分鐘（主要是 LinearSVC 訓練 26244 維特徵）。
