"""
前處理：把影像 resize 成固定大小（預設 224x224）再送進 HOG。
這一步使用現成 API（skimage.transform.resize），HOG 本身仍是手寫的。

為什麼要 resize？
    HOG 特徵長度取決於影像大小，SVM 需要每張影像的特徵維度都一樣，
    所以所有影像要先統一成同一個尺寸。
"""

import numpy as np
from skimage.transform import resize


def preprocess(image, size=(224, 224)):
    """
    1. 轉成 float64
    2. 若是彩色 (H, W, 3)，保留三個通道（hog() 會自動挑梯度最大的通道）
    3. 用雙線性內插 (order=1) resize 到 size，並開啟 anti_aliasing 避免縮小時出現鋸齒
    """
    image = np.asarray(image, dtype=np.float64)
    out_shape = size if image.ndim == 2 else (*size, image.shape[2])
    return resize(image, out_shape, order=1, anti_aliasing=True, preserve_range=True)


def preprocess_dataset(images, size=(224, 224)):
    """對一批影像逐張 resize，回傳 (N, *size) 的陣列。"""
    return np.stack([preprocess(img, size) for img in images])
