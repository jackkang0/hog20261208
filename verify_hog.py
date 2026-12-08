"""
驗證手寫 HOG 的正確性：與 skimage.feature.hog 的輸出逐值比對。
（skimage 只用來「對答案」，hog.py 本身完全沒有用到它）

skimage 使用 hard binning，所以這裡用 binning="hard" 比對。
"""

import numpy as np
from skimage import data, color, transform
from skimage.feature import hog as skimage_hog

from hog import hog as my_hog


def compare(name, image, **kw):
    mine = my_hog(image, binning="hard", **kw)
    ref = skimage_hog(
        image,
        orientations=kw.get("n_bins", 9),
        pixels_per_cell=kw.get("cell_size", (8, 8)),
        cells_per_block=kw.get("block_size", (2, 2)),
        block_norm=kw.get("block_norm", "L2-Hys"),
        transform_sqrt=kw.get("transform_sqrt", False),
        feature_vector=True,
        channel_axis=-1 if image.ndim == 3 else None,
    )
    max_err = np.max(np.abs(mine - ref))
    ok = mine.shape == ref.shape and np.allclose(mine, ref, atol=1e-6)  # 1e-7 等級的差異來自浮點運算順序
    print(f"{name:<38s} 維度 {mine.shape[0]:>6d}  最大誤差 {max_err:.2e}  {'✓ 一致' if ok else '✗ 不一致'}")
    return ok


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    cam = data.camera().astype(np.float64) / 255.0           # 512x512 灰階
    person = transform.resize(color.rgb2gray(data.astronaut()), (128, 64))  # 行人視窗大小
    rgb = data.astronaut()[100:228, 200:264].astype(np.float64) / 255.0     # 128x64 彩色

    results = [
        compare("camera 512x512, 預設參數", cam),
        compare("64x128 視窗（標準行人 HOG 3780 維）", person),
        compare("隨機雜訊 100x77（非整除尺寸）", rng.random((100, 77))),
        compare("camera, 12 bins, 6x6 cell, 3x3 block", cam,
                n_bins=12, cell_size=(6, 6), block_size=(3, 3)),
        compare("camera, L1 正規化", cam, block_norm="L1"),
        compare("camera, L1-sqrt 正規化", cam, block_norm="L1-sqrt"),
        compare("camera, L2 正規化", cam, block_norm="L2"),
        compare("camera, transform_sqrt", cam, transform_sqrt=True),
        compare("彩色 128x64（取最大梯度通道）", rgb),
    ]
    print("\n全部通過！" if all(results) else "\n有測試未通過")
