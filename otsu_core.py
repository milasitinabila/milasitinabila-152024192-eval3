"""
otsu_core.py – Implementasi murni algoritma Otsu tanpa GUI
Bisa dijalankan standalone untuk verifikasi hasil.
Penggunaan:
    python otsu_core.py <path_gambar>
"""

import sys
import numpy as np
import cv2
import time


def otsu_thresholding(image_gray: np.ndarray) -> dict:
    """
    Implementasi Otsu Thresholding dari nol.

    Parameter
    ---------
    image_gray : np.ndarray  shape (H, W), dtype uint8

    Return
    ------
    dict dengan kunci: threshold, binary_image, histogram, between_var, ...
    """

    assert image_gray.ndim == 2, "Input harus citra grayscale 2D"
    t0 = time.perf_counter()

    H, W   = image_gray.shape
    N      = H * W
    levels = np.arange(256, dtype=np.float64)

    # ── Step 2: Histogram ────────────────────────────────────────────────
    hist = np.bincount(image_gray.ravel(), minlength=256).astype(np.int64)

    # ── Step 3: Probabilitas ─────────────────────────────────────────────
    prob = hist / N                                   # p(i) = hist(i) / N

    # ── Step 4: Iterasi threshold ─────────────────────────────────────────
    between_var = np.zeros(256)
    within_var  = np.zeros(256)

    cum_w   = np.cumsum(prob)                         # ω₀(t)  untuk semua t
    cum_mu  = np.cumsum(levels * prob)                # Σ i·p(i) kumulatif
    total_mu = cum_mu[-1]                              # μ_total

    for t in range(256):
        w0 = cum_w[t]
        w1 = 1.0 - w0
        if w0 < 1e-10 or w1 < 1e-10:
            between_var[t] = 0.0
            within_var[t]  = np.inf
            continue

        mu0 = cum_mu[t] / w0
        mu1 = (total_mu - cum_mu[t]) / w1

        # σ²_B = ω₀ · ω₁ · (μ₀ - μ₁)²
        between_var[t] = w0 * w1 * (mu0 - mu1) ** 2

        # σ²_w = ω₀·σ²₀ + ω₁·σ²₁  (dihitung eksplisit)
        var0 = np.sum((levels[:t+1] - mu0)**2 * prob[:t+1])
        var1 = np.sum((levels[t+1:] - mu1)**2 * prob[t+1:])
        if w0 > 0: var0 /= w0
        if w1 > 0: var1 /= w1
        within_var[t] = w0 * var0 + w1 * var1

    # ── Step 5: t* ───────────────────────────────────────────────────────
    t_star  = int(np.argmax(between_var))
    elapsed = time.perf_counter() - t0

    # ── Step 6: Biner ────────────────────────────────────────────────────
    binary  = (image_gray >= t_star).astype(np.uint8) * 255

    return {
        'threshold'   : t_star,
        'binary_image': binary,
        'histogram'   : hist,
        'prob'        : prob,
        'between_var' : between_var,
        'within_var'  : within_var,
        'compute_time': elapsed,
    }


def print_report(result: dict, image_gray: np.ndarray):
    t       = result['threshold']
    bv      = result['between_var']
    wv      = result['within_var']
    elapsed = result['compute_time']
    N       = image_gray.size

    w0 = float(result['prob'][:t+1].sum())
    w1 = 1.0 - w0
    mu0 = float(np.sum(np.arange(t+1, dtype=float) * result['prob'][:t+1])) / w0 if w0 else 0.0
    mu1 = float(np.sum(np.arange(t+1, 256, dtype=float) * result['prob'][t+1:])) / w1 if w1 else 0.0

    n_white = int(np.sum(result['binary_image'] == 255))
    n_black = N - n_white

    sep = "=" * 55
    print(sep)
    print("  LAPORAN OTSU THRESHOLDING")
    print(sep)
    print(f"  Ukuran citra         : {image_gray.shape[1]} × {image_gray.shape[0]} px")
    print(f"  Total piksel         : {N:,}")
    print(f"  Threshold Optimal t* : {t}")
    print(f"  σ²_B maksimum        : {bv[t]:.6f}")
    valid_wv = wv[wv != np.inf]
    print(f"  σ²_w minimum         : {valid_wv.min():.6f}")
    print(f"  ω₀ (BG weight)       : {w0:.6f}  ({w0*100:.1f}%)")
    print(f"  ω₁ (FG weight)       : {w1:.6f}  ({w1*100:.1f}%)")
    print(f"  μ₀ (BG mean)         : {mu0:.3f}")
    print(f"  μ₁ (FG mean)         : {mu1:.3f}")
    print(f"  Piksel putih (FG)    : {n_white:,}  ({n_white/N*100:.1f}%)")
    print(f"  Piksel hitam (BG)    : {n_black:,}  ({n_black/N*100:.1f}%)")
    print(f"  Waktu komputasi      : {elapsed*1000:.3f} ms")
    print(sep)

    # Verifikasi dengan OpenCV
    _, cv_bin = cv2.threshold(image_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # cv2 mengembalikan thresh via retval, ambil dari return value
    retval, _ = cv2.threshold(image_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    print(f"\n  [Verifikasi] Threshold OpenCV cv2 = {int(retval)}")
    print(f"  [Verifikasi] Threshold Implementasi = {t}")
    match = "✔ COCOK" if int(retval) == t else "⚠ BERBEDA (normal jika 1 tingkat)"
    print(f"  Perbandingan: {match}")
    print(sep)


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else None
    if path is None:
        # Buat gambar sintetis untuk demo
        print("[INFO] Tidak ada argumen gambar, membuat citra demo sintetis...")
        img = np.zeros((200, 200), dtype=np.uint8)
        img[50:150, 50:150] = 180          # persegi terang di tengah
        img += np.random.randint(0, 20, img.shape, dtype=np.uint8)
        gray = img
    else:
        bgr  = cv2.imread(path)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    result = otsu_thresholding(gray)
    print_report(result, gray)

    # Simpan output
    out_path = "output_otsu_cli.png"
    cv2.imwrite(out_path, result['binary_image'])
    print(f"\n[INFO] Hasil disimpan ke: {out_path}")
