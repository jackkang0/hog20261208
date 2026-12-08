"""
手寫 HOG（Histogram of Oriented Gradients）特徵擷取
====================================================
只用 NumPy，不呼叫 skimage.feature.hog 或 cv2.HOGDescriptor。

整體流程（Dalal & Triggs, 2005）：
    1. (可選) Gamma / 平方根壓縮
    2. 計算每個像素的梯度 gx, gy  → 梯度大小 magnitude、梯度方向 orientation
    3. 把影像切成 cell（預設 8x8 像素），每個 cell 統計一個方向直方圖（預設 9 個 bin，0~180 度）
    4. 把相鄰 cell 組成 block（預設 2x2 個 cell），在 block 內做正規化（L2-Hys）
    5. 把所有 block 的向量串起來 → 最終特徵向量

binning 參數：
    "hard"：每個像素只投票給它所在的那一個 bin（與 skimage 的實作相同，可用來逐值驗證）
    "soft"：每個像素依照與兩個相鄰 bin 中心的距離，線性分配到兩個 bin（原始論文的作法，
            能減少方向量化造成的跳動）
"""

import numpy as np


# ---------------------------------------------------------------------------
# 步驟 1：計算梯度
# ---------------------------------------------------------------------------
def compute_gradients(image):
    """
    用最簡單的一維中心差分核 [-1, 0, 1] 計算梯度。
    論文實驗發現這個簡單的核比 Sobel 等平滑過的核效果更好。

    回傳：
        g_row：沿「列」方向（垂直，y）的梯度
        g_col：沿「行」方向（水平，x）的梯度
    邊界像素沒有左右（上下）鄰居，梯度設為 0（與 skimage 相同）。
    """
    image = image.astype(np.float64)
    g_row = np.zeros_like(image)
    g_col = np.zeros_like(image)

    # 垂直梯度：下面一列 - 上面一列
    g_row[1:-1, :] = image[2:, :] - image[:-2, :]
    # 水平梯度：右邊一行 - 左邊一行
    g_col[:, 1:-1] = image[:, 2:] - image[:, :-2]
    return g_row, g_col


def magnitude_orientation(g_row, g_col):
    """
    由梯度分量算出：
        大小 magnitude = sqrt(gx^2 + gy^2)
        方向 orientation = atan2(gy, gx)，轉成角度並取 mod 180
    使用「無號」方向（0~180 度）：亮→暗 與 暗→亮 的邊被視為同一種方向，
    這對行人、數字這類物體效果較好。
    """
    magnitude = np.sqrt(g_row ** 2 + g_col ** 2)
    orientation = np.rad2deg(np.arctan2(g_row, g_col)) % 180.0
    return magnitude, orientation


# ---------------------------------------------------------------------------
# 步驟 2：cell 方向直方圖
# ---------------------------------------------------------------------------
def cell_histograms(magnitude, orientation, cell_size=(8, 8), n_bins=9,
                    binning="hard"):
    """
    把影像切成 cell，對每個 cell 統計方向直方圖（以梯度大小作為投票權重）。

    回傳形狀：(n_cells_row, n_cells_col, n_bins)
    """
    cr, cc = cell_size
    H, W = magnitude.shape
    n_cells_row = H // cr          # 不足一個 cell 的邊緣像素直接捨棄
    n_cells_col = W // cc
    bin_width = 180.0 / n_bins     # 每個 bin 涵蓋的角度，例如 9 bin → 20 度

    # 只保留能整除成 cell 的區域
    mag = magnitude[:n_cells_row * cr, :n_cells_col * cc]
    ori = orientation[:n_cells_row * cr, :n_cells_col * cc]

    # ---- 計算每個像素要投票到哪個 bin、投多少 ----
    if binning == "hard":
        # 直接把角度除以 bin 寬度取整數，例如 45 度 → bin 2（40~60 度）
        bin_lo = np.floor(ori / bin_width).astype(int) % n_bins
        w_lo = mag                          # 全部權重給這個 bin
        bin_hi = bin_lo                     # 沒有第二個 bin
        w_hi = np.zeros_like(mag)
    elif binning == "soft":
        # bin i 的中心角度在 (i + 0.5) * bin_width，例如 10, 30, 50, ... 170 度
        # 找出像素角度左右兩個 bin 中心，依距離線性分配權重
        pos = ori / bin_width - 0.5         # 以「bin 中心」為整數點的座標
        lo = np.floor(pos)
        frac = pos - lo                     # 離左邊 bin 中心的比例距離（0~1）
        bin_lo = lo.astype(int) % n_bins    # 角度是循環的：0 度旁邊是 170 度那個 bin
        bin_hi = (bin_lo + 1) % n_bins
        w_lo = mag * (1.0 - frac)           # 越靠近左邊中心，左邊拿越多
        w_hi = mag * frac
    else:
        raise ValueError("binning 必須是 'hard' 或 'soft'")

    # ---- 把每個像素歸到它所屬的 cell ----
    # 將 (H, W) 重新排成 (n_cells_row, cr, n_cells_col, cc)，即可快速對應 cell 編號
    def to_cells(a):
        return a.reshape(n_cells_row, cr, n_cells_col, cc)

    hist = np.zeros((n_cells_row, n_cells_col, n_bins))
    cell_r = np.arange(n_cells_row)[:, None, None, None]
    cell_c = np.arange(n_cells_col)[None, None, :, None]
    cell_r = np.broadcast_to(cell_r, (n_cells_row, cr, n_cells_col, cc))
    cell_c = np.broadcast_to(cell_c, (n_cells_row, cr, n_cells_col, cc))

    # np.add.at 會正確累加重複索引（同一個 cell、同一個 bin 有多個像素投票）
    np.add.at(hist, (cell_r, cell_c, to_cells(bin_lo)), to_cells(w_lo))
    np.add.at(hist, (cell_r, cell_c, to_cells(bin_hi)), to_cells(w_hi))

    # 除以 cell 像素數 → 平均（skimage 也是這樣做；對正規化後的結果沒有影響）
    hist /= (cr * cc)
    return hist


# ---------------------------------------------------------------------------
# 步驟 3：block 正規化
# ---------------------------------------------------------------------------
def normalize_block(block, method="L2-Hys", eps=1e-5):
    """
    對 block（多個 cell 直方圖串起來的向量）做正規化，降低光照、對比變化的影響。
    block 的形狀為 (..., block_r, block_c, n_bins)，最後三個軸視為「一個 block」，
    前面的軸可以是很多個 block，一次全部算完（向量化，比 for 迴圈快很多）。

    L2-Hys：先做 L2 正規化 → 把大於 0.2 的值截斷成 0.2 → 再做一次 L2 正規化
            （截斷可以避免少數非常強的邊主導整個 block）
    """
    axes = (-3, -2, -1)   # 在每個 block 內部加總

    def l1(x):
        return np.sum(np.abs(x), axis=axes, keepdims=True)

    def l2(x):
        return np.sqrt(np.sum(x ** 2, axis=axes, keepdims=True) + eps ** 2)

    if method == "L1":
        return block / (l1(block) + eps)
    if method == "L1-sqrt":
        return np.sqrt(block / (l1(block) + eps))
    if method == "L2":
        return block / l2(block)
    if method == "L2-Hys":
        out = block / l2(block)
        out = np.minimum(out, 0.2)
        out = out / l2(out)
        return out
    raise ValueError(f"未知的正規化方法：{method}")


def block_normalize(hist, block_size=(2, 2), method="L2-Hys"):
    """
    用大小為 block_size（單位：cell）的視窗，以 1 個 cell 為步長滑動。
    相鄰 block 會重疊，所以同一個 cell 會在不同 block 中被不同方式正規化，
    這是 HOG 效果好的關鍵之一。

    回傳形狀：(n_blocks_row, n_blocks_col, block_r, block_c, n_bins)
    """
    br, bc = block_size
    n_cells_row, n_cells_col, n_bins = hist.shape
    n_blocks_row = n_cells_row - br + 1
    n_blocks_col = n_cells_col - bc + 1
    if n_blocks_row < 1 or n_blocks_col < 1:
        raise ValueError("影像太小，連一個 block 都放不下")

    # 等同於：
    #   for r in range(n_blocks_row):
    #       for c in range(n_blocks_col):
    #           blocks[r, c] = hist[r:r+br, c:c+bc, :]
    # 用 sliding_window_view 一次取出所有滑動視窗（不複製記憶體）
    windows = np.lib.stride_tricks.sliding_window_view(hist, (br, bc), axis=(0, 1))
    # windows 形狀為 (n_blocks_row, n_blocks_col, n_bins, br, bc)，把 bin 軸移到最後
    blocks = windows.transpose(0, 1, 3, 4, 2)
    return normalize_block(blocks, method)


# ---------------------------------------------------------------------------
# 完整 HOG
# ---------------------------------------------------------------------------
def hog(image, n_bins=9, cell_size=(8, 8), block_size=(2, 2),
        block_norm="L2-Hys", binning="hard", transform_sqrt=False,
        return_hist=False):
    """
    計算一張灰階影像的 HOG 特徵向量。

    參數：
        image          ：2D 灰階影像（若給 3D 彩色影像，會在每個像素挑梯度最大的通道）
        n_bins         ：方向 bin 數，預設 9（每 20 度一個）
        cell_size      ：每個 cell 的像素大小 (rows, cols)
        block_size     ：每個 block 由幾個 cell 組成 (rows, cols)
        block_norm     ："L1", "L1-sqrt", "L2", "L2-Hys"
        binning        ："hard" 或 "soft"（見檔案開頭說明）
        transform_sqrt ：是否先對像素值取平方根（gamma 壓縮）
        return_hist    ：若為 True，額外回傳 cell 直方圖（方便視覺化）

    特徵長度 = n_blocks_row * n_blocks_col * block_r * block_c * n_bins
    例如 64x128 的行人視窗：7 * 15 * 2 * 2 * 9 = 3780 維
    """
    image = np.asarray(image, dtype=np.float64)
    if transform_sqrt:
        image = np.sqrt(image)

    # 步驟 1：梯度
    if image.ndim == 2:
        g_row, g_col = compute_gradients(image)
    elif image.ndim == 3:
        # 彩色影像：每個通道各算一次梯度，每個像素取梯度大小最大的那個通道
        grads = [compute_gradients(image[..., ch]) for ch in range(image.shape[2])]
        g_rows = np.stack([g[0] for g in grads], axis=-1)
        g_cols = np.stack([g[1] for g in grads], axis=-1)
        best = np.argmax(g_rows ** 2 + g_cols ** 2, axis=-1)[..., None]
        g_row = np.take_along_axis(g_rows, best, axis=-1)[..., 0]
        g_col = np.take_along_axis(g_cols, best, axis=-1)[..., 0]
    else:
        raise ValueError("影像必須是 2D（灰階）或 3D（彩色）")

    magnitude, orientation = magnitude_orientation(g_row, g_col)

    # 步驟 2：cell 直方圖
    hist = cell_histograms(magnitude, orientation, cell_size, n_bins, binning)

    # 步驟 3：block 正規化
    blocks = block_normalize(hist, block_size, block_norm)

    # 步驟 4：攤平成一維特徵向量
    feature = blocks.ravel()
    if return_hist:
        return feature, hist
    return feature


def hog_dataset(images, **kwargs):
    """對一批影像逐張計算 HOG，回傳 (N, D) 的特徵矩陣。"""
    return np.stack([hog(img, **kwargs) for img in images])


# ---------------------------------------------------------------------------
# 視覺化：在每個 cell 畫出各方向的線段，長度代表該方向的強度
# ---------------------------------------------------------------------------
def visualize_hog(hist, cell_size=(8, 8)):
    """
    回傳一張與原圖（裁切後）同大小的影像，用線段表示每個 cell 的方向直方圖。
    注意：梯度方向與「邊」的方向垂直，所以線段畫在梯度方向 + 90 度。
    """
    cr, cc = cell_size
    n_r, n_c, n_bins = hist.shape
    canvas = np.zeros((n_r * cr, n_c * cc))
    radius = min(cr, cc) / 2 - 1
    bin_width = 180.0 / n_bins
    for r in range(n_r):
        for c in range(n_c):
            cy, cx = r * cr + cr / 2, c * cc + cc / 2
            for b in range(n_bins):
                theta = np.deg2rad((b + 0.5) * bin_width + 90)  # 邊的方向
                # 沿著線段取樣點，逐點把強度加到畫布上（純 NumPy 畫線）
                t = np.linspace(-radius, radius, int(4 * radius) + 1)
                ys = np.clip(np.round(cy + t * np.sin(theta)).astype(int), 0, canvas.shape[0] - 1)
                xs = np.clip(np.round(cx + t * np.cos(theta)).astype(int), 0, canvas.shape[1] - 1)
                canvas[ys, xs] = np.maximum(canvas[ys, xs], hist[r, c, b])
    return canvas
