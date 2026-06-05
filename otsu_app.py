"""
=============================================================
  Otsu Thresholding - Implementasi GUI dengan PyQt5
  Mata Kuliah: IFB 206 Komputasi Paralel
  Institut Teknologi Nasional (ITENAS) Bandung
=============================================================

ALGORITMA OTSU THRESHOLDING - STEP BY STEP:

    Step 1: Load gambar dan konversi ke Grayscale
    Step 2: Hitung Histogram (distribusi intensitas piksel 0-255)
    Step 3: Normalisasi Histogram → Probabilitas tiap level intensitas
    Step 4: Iterasi setiap nilai threshold t (0 s/d 255):
            - Hitung bobot kelas (ω₀, ω₁)
            - Hitung mean kelas (μ₀, μ₁)
            - Hitung Between-Class Variance: σ²_B(t) = ω₀·ω₁·(μ₀-μ₁)²
    Step 5: Pilih t* yang menghasilkan σ²_B maksimum
    Step 6: Terapkan threshold → piksel < t* = 0 (hitam), ≥ t* = 255 (putih)

Rumus Within-Class Variance (ekuivalen, diminimalkan):
    σ²_w(t) = ω₀(t)·σ²₀(t) + ω₁(t)·σ²₁(t)

Karena memaksimalkan σ²_B = memaksimalkan σ²_Total - σ²_w,
maka keduanya memberikan hasil threshold yang sama.
"""

import sys
import os
import time
import numpy as np
import cv2
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QSlider, QGroupBox, QGridLayout,
    QTextEdit, QProgressBar, QSplitter, QFrame, QScrollArea, QTabWidget,
    QCheckBox, QSpinBox, QComboBox, QStatusBar, QSizePolicy
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt5.QtGui import QImage, QPixmap, QFont, QPalette, QColor, QIcon
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import warnings
warnings.filterwarnings('ignore')


# ─────────────────────────────────────────────────────────────────────────────
#  WORKER THREAD – supaya GUI tidak freeze saat proses berat
# ─────────────────────────────────────────────────────────────────────────────
class OtsuWorker(QThread):
    """Thread terpisah untuk komputasi Otsu agar GUI tetap responsif."""
    progress_signal   = pyqtSignal(int)          # 0-100
    log_signal        = pyqtSignal(str)           # pesan log
    result_signal     = pyqtSignal(dict)          # hasil akhir
    error_signal      = pyqtSignal(str)           # pesan error

    def __init__(self, image_gray, manual_threshold=None):
        super().__init__()
        self.image_gray       = image_gray
        self.manual_threshold = manual_threshold  # None = otomatis

    # ── INTI ALGORITMA OTSU ───────────────────────────────────────────────
    def compute_otsu(self, image_gray):
        """
        Implementasi Otsu Thresholding dari nol (tanpa cv2.threshold).

        Return dict berisi:
            threshold      : nilai t* optimal
            binary_image   : citra biner hasil threshold
            histogram      : array frekuensi (256,)
            prob           : probabilitas (256,)
            between_var    : array σ²_B untuk setiap t (256,)
            within_var     : array σ²_w untuk setiap t (256,)
            class_weights  : (ω₀, ω₁) pada t*
            class_means    : (μ₀, μ₁) pada t*
            class_vars     : (σ²₀, σ²₁) pada t*
            max_between    : σ²_B maksimum
            min_within     : σ²_w minimum
            compute_time   : waktu komputasi (detik)
        """
        t_start = time.perf_counter()

        # ── Step 1: Pastikan citra grayscale 8-bit ─────────────────────────
        self.log_signal.emit("📌 Step 1: Memvalidasi citra input...")
        if image_gray.ndim != 2:
            raise ValueError("Citra harus grayscale 2D!")
        h, w = image_gray.shape
        N_pixels = h * w
        self.log_signal.emit(f"   ✔ Ukuran citra: {w} × {h} px  ({N_pixels:,} piksel)")
        self.progress_signal.emit(10)

        # ── Step 2: Hitung Histogram ───────────────────────────────────────
        self.log_signal.emit("📌 Step 2: Menghitung Histogram intensitas piksel...")
        histogram = np.zeros(256, dtype=np.int64)
        for intensity in range(256):
            histogram[intensity] = np.sum(image_gray == intensity)
        self.log_signal.emit(f"   ✔ Histogram dihitung: 256 level intensitas")
        self.log_signal.emit(f"   ✔ Total piksel dikonfirmasi: {histogram.sum():,}")
        self.progress_signal.emit(25)

        # ── Step 3: Normalisasi → Probabilitas ────────────────────────────
        self.log_signal.emit("📌 Step 3: Normalisasi Histogram → Probabilitas p(i)...")
        prob = histogram.astype(float) / N_pixels
        self.log_signal.emit(f"   ✔ p(i) = histogram(i) / {N_pixels:,}   [Σp(i) = {prob.sum():.6f}]")
        self.progress_signal.emit(35)

        # ── Step 4: Iterasi threshold 0-255 ───────────────────────────────
        self.log_signal.emit("📌 Step 4: Iterasi threshold t = 0 … 255...")
        self.log_signal.emit("   Menghitung ω, μ, σ² untuk setiap nilai t...")

        between_var = np.zeros(256, dtype=float)
        within_var  = np.zeros(256, dtype=float)
        intensities = np.arange(256, dtype=float)

        for t in range(256):
            # Kelas 0 (latar belakang): piksel dengan intensitas 0..t
            w0 = prob[:t+1].sum()        # ω₀ = bobot kelas 0
            w1 = prob[t+1:].sum()        # ω₁ = bobot kelas 1

            if w0 == 0 or w1 == 0:
                between_var[t] = 0.0
                within_var[t]  = float('inf')
                continue

            mu0 = (intensities[:t+1] * prob[:t+1]).sum() / w0   # μ₀
            mu1 = (intensities[t+1:] * prob[t+1:]).sum() / w1   # μ₁

            # Between-Class Variance: σ²_B = ω₀·ω₁·(μ₀-μ₁)²
            between_var[t] = w0 * w1 * (mu0 - mu1) ** 2

            # Within-Class Variance: σ²_w = ω₀·σ²₀ + ω₁·σ²₁
            var0 = ((intensities[:t+1] - mu0)**2 * prob[:t+1]).sum() / w0
            var1 = ((intensities[t+1:] - mu1)**2 * prob[t+1:]).sum() / w1
            within_var[t] = w0 * var0 + w1 * var1

            if t % 50 == 0:
                self.progress_signal.emit(35 + int(t / 256 * 35))

        self.progress_signal.emit(70)

        # ── Step 5: Pilih t* (argmax Between-Class Variance) ─────────────
        self.log_signal.emit("📌 Step 5: Memilih threshold optimal t*...")
        t_star     = int(np.argmax(between_var))
        max_bv     = float(between_var[t_star])
        valid_wv   = within_var[within_var != float('inf')]
        min_wv     = float(valid_wv.min()) if len(valid_wv) else 0.0

        # Hitung statistik detail pada t*
        w0_star = float(prob[:t_star+1].sum())
        w1_star = float(prob[t_star+1:].sum())
        mu0_star = float((intensities[:t_star+1] * prob[:t_star+1]).sum() / w0_star) if w0_star > 0 else 0.0
        mu1_star = float((intensities[t_star+1:] * prob[t_star+1:]).sum() / w1_star) if w1_star > 0 else 0.0
        var0_star = float(((intensities[:t_star+1] - mu0_star)**2 * prob[:t_star+1]).sum() / w0_star) if w0_star > 0 else 0.0
        var1_star = float(((intensities[t_star+1:] - mu1_star)**2 * prob[t_star+1:]).sum() / w1_star) if w1_star > 0 else 0.0

        self.log_signal.emit(f"   ✔ Threshold Optimal (t*)  = {t_star}")
        self.log_signal.emit(f"   ✔ Between-Class Variance  = {max_bv:.4f}")
        self.log_signal.emit(f"   ✔ Within-Class Variance   = {within_var[t_star]:.4f}")
        self.log_signal.emit(f"   ✔ ω₀ = {w0_star:.4f} | ω₁ = {w1_star:.4f}")
        self.log_signal.emit(f"   ✔ μ₀ = {mu0_star:.2f}  | μ₁ = {mu1_star:.2f}")
        self.log_signal.emit(f"   ✔ σ²₀= {var0_star:.2f}  | σ²₁= {var1_star:.2f}")
        self.progress_signal.emit(80)

        # ── Step 6: Terapkan threshold → citra biner ──────────────────────
        self.log_signal.emit("📌 Step 6: Menerapkan threshold → citra biner...")
        threshold_used = self.manual_threshold if self.manual_threshold is not None else t_star
        binary_image = np.where(image_gray >= threshold_used, 255, 0).astype(np.uint8)
        n_white = int(np.sum(binary_image == 255))
        n_black = int(np.sum(binary_image == 0))
        self.log_signal.emit(f"   ✔ Threshold diterapkan: t = {threshold_used}")
        self.log_signal.emit(f"   ✔ Piksel putih (objek/fg) : {n_white:,} ({n_white/N_pixels*100:.1f}%)")
        self.log_signal.emit(f"   ✔ Piksel hitam (bg)       : {n_black:,} ({n_black/N_pixels*100:.1f}%)")

        t_end = time.perf_counter()
        elapsed = t_end - t_start
        self.log_signal.emit(f"\n⏱  Waktu komputasi: {elapsed*1000:.2f} ms")

        return {
            'threshold'      : t_star,
            'threshold_used' : threshold_used,
            'binary_image'   : binary_image,
            'histogram'      : histogram,
            'prob'           : prob,
            'between_var'    : between_var,
            'within_var'     : within_var,
            'class_weights'  : (w0_star, w1_star),
            'class_means'    : (mu0_star, mu1_star),
            'class_vars'     : (var0_star, var1_star),
            'max_between'    : max_bv,
            'min_within'     : min_wv,
            'compute_time'   : elapsed,
            'n_white'        : n_white,
            'n_black'        : n_black,
            'n_pixels'       : N_pixels,
        }

    def run(self):
        try:
            self.log_signal.emit("=" * 55)
            self.log_signal.emit("  OTSU THRESHOLDING – KOMPUTASI DIMULAI")
            self.log_signal.emit("=" * 55)
            result = self.compute_otsu(self.image_gray)
            self.progress_signal.emit(100)
            self.log_signal.emit("\n✅ Komputasi selesai!")
            self.result_signal.emit(result)
        except Exception as e:
            self.error_signal.emit(str(e))


# ─────────────────────────────────────────────────────────────────────────────
#  MATPLOTLIB CANVAS – plot histogram & variance curve
# ─────────────────────────────────────────────────────────────────────────────
class MplCanvas(FigureCanvas):
    def __init__(self, parent=None, width=8, height=4, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi, facecolor='#1e1e2e')
        super().__init__(self.fig)
        self.setParent(parent)
        self.fig.tight_layout(pad=1.5)


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN WINDOW
# ─────────────────────────────────────────────────────────────────────────────
class OtsuThresholdingApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Otsu Thresholding – IFB 206 Komputasi Paralel | ITENAS Bandung")
        self.setMinimumSize(1280, 800)

        # State
        self.original_image  = None
        self.gray_image      = None
        self.result_data     = None
        self.worker          = None

        self._build_ui()
        self._apply_dark_theme()
        self.statusBar().showMessage("Selamat datang! Mulai dengan membuka gambar (Ctrl+O)")

    # ── UI BUILDER ────────────────────────────────────────────────────────
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setSpacing(6)
        root_layout.setContentsMargins(8, 8, 8, 8)

        # ── Header ────────────────────────────────────────────────────────
        header = QFrame()
        header.setFixedHeight(64)
        header.setObjectName("header")
        hlay = QHBoxLayout(header)
        title_lbl = QLabel("⬛ Otsu Thresholding  |  IFB 206 Komputasi Paralel")
        title_lbl.setObjectName("titleLabel")
        subtitle_lbl = QLabel("Institut Teknologi Nasional (ITENAS) Bandung  ·  Semester Genap 2025/2026")
        subtitle_lbl.setObjectName("subtitleLabel")
        vt = QVBoxLayout()
        vt.addWidget(title_lbl)
        vt.addWidget(subtitle_lbl)
        hlay.addLayout(vt)
        hlay.addStretch()
        # Toolbar buttons
        for (text, slot, tip) in [
            ("📂  Buka Gambar",  self.open_image,     "Ctrl+O"),
            ("⚡  Proses Otsu",  self.run_otsu,       "Ctrl+R"),
            ("💾  Simpan Hasil", self.save_result,    "Ctrl+S"),
            ("🔄  Reset",        self.reset_all,      "Ctrl+W"),
        ]:
            btn = QPushButton(text)
            btn.setToolTip(f"{tip}")
            btn.setObjectName("toolbarBtn")
            btn.clicked.connect(slot)
            hlay.addWidget(btn)
        root_layout.addWidget(header)

        # ── Main splitter ─────────────────────────────────────────────────
        splitter = QSplitter(Qt.Horizontal)

        # LEFT: controls + log
        left_panel = QWidget()
        left_panel.setFixedWidth(290)
        llay = QVBoxLayout(left_panel)
        llay.setSpacing(6)

        # Options group
        opt_group = QGroupBox("⚙  Opsi Threshold")
        opt_group.setObjectName("groupBox")
        og = QVBoxLayout(opt_group)

        self.auto_check = QCheckBox("Otomatis (Otsu)")
        self.auto_check.setChecked(True)
        self.auto_check.stateChanged.connect(self._toggle_manual)
        og.addWidget(self.auto_check)

        mrow = QHBoxLayout()
        self.manual_label = QLabel("Manual  t =")
        self.manual_label.setEnabled(False)
        self.threshold_spin = QSpinBox()
        self.threshold_spin.setRange(0, 255)
        self.threshold_spin.setValue(128)
        self.threshold_spin.setEnabled(False)
        self.threshold_spin.valueChanged.connect(self._on_manual_change)
        mrow.addWidget(self.manual_label)
        mrow.addWidget(self.threshold_spin)
        og.addLayout(mrow)

        self.threshold_slider = QSlider(Qt.Horizontal)
        self.threshold_slider.setRange(0, 255)
        self.threshold_slider.setValue(128)
        self.threshold_slider.setEnabled(False)
        self.threshold_slider.valueChanged.connect(self.threshold_spin.setValue)
        self.threshold_spin.valueChanged.connect(self.threshold_slider.setValue)
        og.addWidget(self.threshold_slider)

        llay.addWidget(opt_group)

        # Info group
        info_group = QGroupBox("📊  Statistik Hasil")
        info_group.setObjectName("groupBox")
        ig = QGridLayout(info_group)
        self.stat_labels = {}
        stats = [
            ("t* Optimal",        "otsu_t"),
            ("t Digunakan",       "t_used"),
            ("σ²_B Maks",         "bv_max"),
            ("σ²_w Min",          "wv_min"),
            ("ω₀ (BG)",           "w0"),
            ("ω₁ (FG)",           "w1"),
            ("μ₀ (BG mean)",      "mu0"),
            ("μ₁ (FG mean)",      "mu1"),
            ("Piksel Putih",      "n_white"),
            ("Piksel Hitam",      "n_black"),
            ("Waktu (ms)",        "time_ms"),
        ]
        for row, (label, key) in enumerate(stats):
            lbl_k = QLabel(label + ":")
            lbl_k.setObjectName("statKey")
            lbl_v = QLabel("—")
            lbl_v.setObjectName("statVal")
            ig.addWidget(lbl_k, row, 0)
            ig.addWidget(lbl_v, row, 1)
            self.stat_labels[key] = lbl_v
        llay.addWidget(info_group)

        # Progress
        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFormat("Siap")
        llay.addWidget(self.progress_bar)

        llay.addStretch()
        splitter.addWidget(left_panel)

        # CENTER: image panels + charts tabs
        center = QWidget()
        clay = QVBoxLayout(center)
        clay.setSpacing(6)

        # Image row
        img_row = QFrame()
        img_row.setObjectName("imgRow")
        img_row.setFixedHeight(280)
        ilay = QHBoxLayout(img_row)
        ilay.setSpacing(8)

        self.panel_orig   = self._make_image_panel("🖼  Citra Asli (Original)",   "origPanel")
        self.panel_gray   = self._make_image_panel("🔘  Citra Grayscale",         "grayPanel")
        self.panel_binary = self._make_image_panel("⬛  Citra Biner (Hasil Otsu)", "binPanel")
        ilay.addWidget(self.panel_orig)
        ilay.addWidget(self.panel_gray)
        ilay.addWidget(self.panel_binary)
        clay.addWidget(img_row)

        # Charts tabs
        tab_widget = QTabWidget()
        tab_widget.setObjectName("tabWidget")

        # Tab 1: Histogram + variance
        self.canvas_hist = MplCanvas(width=9, height=3.5, dpi=100)
        tab_widget.addTab(self.canvas_hist, "📈  Histogram & Variance")

        # Tab 2: Log
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setObjectName("logText")
        self.log_text.setFont(QFont("Courier New", 9))
        tab_widget.addTab(self.log_text, "📋  Log Komputasi")

        clay.addWidget(tab_widget)
        splitter.addWidget(center)
        splitter.setStretchFactor(1, 3)

        root_layout.addWidget(splitter)

        # Status bar
        self.setStatusBar(QStatusBar())

    def _make_image_panel(self, title, obj_name):
        frame = QFrame()
        frame.setObjectName(obj_name)
        lay = QVBoxLayout(frame)
        lay.setContentsMargins(4, 4, 4, 4)
        lbl_title = QLabel(title)
        lbl_title.setObjectName("panelTitle")
        lbl_title.setAlignment(Qt.AlignCenter)
        lbl_img = QLabel("[ Belum ada gambar ]")
        lbl_img.setObjectName("imgLabel")
        lbl_img.setAlignment(Qt.AlignCenter)
        lbl_img.setMinimumSize(200, 200)
        lbl_img.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        lay.addWidget(lbl_title)
        lay.addWidget(lbl_img)
        frame._img_label = lbl_img
        return frame

    # ── THEME ─────────────────────────────────────────────────────────────
    def _apply_dark_theme(self):
        self.setStyleSheet("""
            QMainWindow, QWidget {
                background-color: #1e1e2e;
                color: #cdd6f4;
                font-family: 'Segoe UI', sans-serif;
                font-size: 13px;
            }
            #header {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #181825, stop:1 #313244);
                border-bottom: 2px solid #89b4fa;
                border-radius: 6px;
            }
            #titleLabel {
                font-size: 16px;
                font-weight: bold;
                color: #89b4fa;
            }
            #subtitleLabel {
                font-size: 11px;
                color: #a6adc8;
            }
            #toolbarBtn {
                background: #313244;
                color: #cdd6f4;
                border: 1px solid #45475a;
                border-radius: 6px;
                padding: 8px 14px;
                font-weight: 600;
            }
            #toolbarBtn:hover  { background: #89b4fa; color: #1e1e2e; }
            #toolbarBtn:pressed{ background: #74c7ec; }
            #groupBox {
                border: 1px solid #45475a;
                border-radius: 6px;
                margin-top: 8px;
                padding: 8px;
                color: #89b4fa;
                font-weight: bold;
            }
            #groupBox::title  { subcontrol-origin: margin; left: 8px; }
            #statKey { color: #a6adc8; }
            #statVal { color: #a6e3a1; font-weight: bold; }
            QSlider::groove:horizontal {
                height: 4px;
                background: #45475a;
                border-radius: 2px;
            }
            QSlider::handle:horizontal {
                background: #89b4fa;
                width: 14px;
                height: 14px;
                margin: -5px 0;
                border-radius: 7px;
            }
            QSlider::sub-page:horizontal { background: #89b4fa; border-radius: 2px; }
            QSpinBox {
                background: #313244;
                border: 1px solid #45475a;
                border-radius: 4px;
                padding: 2px 4px;
                color: #cdd6f4;
            }
            QProgressBar {
                background: #313244;
                border: 1px solid #45475a;
                border-radius: 4px;
                height: 18px;
                text-align: center;
                color: #1e1e2e;
            }
            QProgressBar::chunk { background: #89b4fa; border-radius: 4px; }
            #imgRow { background: #181825; border-radius: 8px; }
            #origPanel, #grayPanel, #binPanel {
                background: #313244;
                border-radius: 6px;
                border: 1px solid #45475a;
            }
            #panelTitle {
                color: #89b4fa;
                font-weight: bold;
                font-size: 12px;
            }
            #imgLabel { color: #585b70; font-size: 11px; }
            QTabWidget::pane  { border: 1px solid #45475a; border-radius: 4px; }
            QTabBar::tab {
                background: #313244;
                color: #a6adc8;
                border: 1px solid #45475a;
                padding: 6px 16px;
                border-radius: 4px 4px 0 0;
            }
            QTabBar::tab:selected { background: #45475a; color: #89b4fa; font-weight: bold; }
            #logText {
                background: #181825;
                color: #a6e3a1;
                border: none;
                font-size: 11px;
            }
            QCheckBox { color: #cdd6f4; }
            QCheckBox::indicator:checked { background: #89b4fa; border-radius: 3px; }
            QScrollBar:vertical {
                background: #313244; width: 8px; border-radius: 4px;
            }
            QScrollBar::handle:vertical {
                background: #585b70; border-radius: 4px;
            }
            QStatusBar { color: #a6adc8; font-size: 11px; }
        """)

    def _toggle_manual(self, state):
        is_manual = not self.auto_check.isChecked()
        self.manual_label.setEnabled(is_manual)
        self.threshold_spin.setEnabled(is_manual)
        self.threshold_slider.setEnabled(is_manual)

    def _on_manual_change(self, val):
        if not self.auto_check.isChecked() and self.gray_image is not None and self.result_data:
            # Terapkan ulang threshold manual
            binary = np.where(self.gray_image >= val, 255, 0).astype(np.uint8)
            self._show_image(self.panel_binary, binary)
            self.stat_labels['t_used'].setText(str(val))

    # ── OPEN IMAGE ────────────────────────────────────────────────────────
    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Pilih Gambar", "",
            "Image Files (*.png *.jpg *.jpeg *.bmp *.tiff *.tif *.webp)"
        )
        if not path:
            return
        img_bgr = cv2.imread(path)
        if img_bgr is None:
            self.statusBar().showMessage("❌ Gagal membuka gambar!")
            return
        self.original_image = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        self.gray_image      = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

        self._show_image(self.panel_orig,   self.original_image, color=True)
        self._show_image(self.panel_gray,   self.gray_image)
        self.panel_binary._img_label.setText("[ Tekan ⚡ Proses Otsu ]")

        fname = os.path.basename(path)
        h, w  = self.gray_image.shape
        self.statusBar().showMessage(
            f"✔ Gambar dimuat: {fname}  |  Ukuran: {w}×{h} px  |  Tekan ⚡ untuk memproses"
        )
        self.log_text.clear()
        self.log_text.append(f"[INFO] Gambar dibuka: {path}")
        self.log_text.append(f"[INFO] Ukuran: {w} × {h} piksel\n")
        self._reset_charts()
        self.result_data = None

    # ── RUN OTSU ──────────────────────────────────────────────────────────
    def run_otsu(self):
        if self.gray_image is None:
            self.statusBar().showMessage("⚠ Buka gambar terlebih dahulu!")
            return
        if self.worker and self.worker.isRunning():
            return

        manual = None if self.auto_check.isChecked() else self.threshold_spin.value()

        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("Memproses…")
        self.log_text.clear()

        self.worker = OtsuWorker(self.gray_image, manual_threshold=manual)
        self.worker.progress_signal.connect(self._on_progress)
        self.worker.log_signal.connect(self._on_log)
        self.worker.result_signal.connect(self._on_result)
        self.worker.error_signal.connect(self._on_error)
        self.worker.start()

    def _on_progress(self, val):
        self.progress_bar.setValue(val)
        self.progress_bar.setFormat(f"{val}%")

    def _on_log(self, msg):
        self.log_text.append(msg)
        self.log_text.moveCursor(self.log_text.textCursor().End)

    def _on_result(self, data):
        self.result_data = data
        self.progress_bar.setFormat("Selesai ✔")

        # Tampilkan citra biner
        self._show_image(self.panel_binary, data['binary_image'])

        # Update statistik
        self.stat_labels['otsu_t'].setText(str(data['threshold']))
        self.stat_labels['t_used'].setText(str(data['threshold_used']))
        self.stat_labels['bv_max'].setText(f"{data['max_between']:.4f}")
        self.stat_labels['wv_min'].setText(f"{data['min_within']:.4f}")
        w0, w1   = data['class_weights']
        mu0, mu1 = data['class_means']
        self.stat_labels['w0'].setText(f"{w0:.4f}")
        self.stat_labels['w1'].setText(f"{w1:.4f}")
        self.stat_labels['mu0'].setText(f"{mu0:.2f}")
        self.stat_labels['mu1'].setText(f"{mu1:.2f}")
        self.stat_labels['n_white'].setText(f"{data['n_white']:,}")
        self.stat_labels['n_black'].setText(f"{data['n_black']:,}")
        self.stat_labels['time_ms'].setText(f"{data['compute_time']*1000:.1f}")

        # Plot charts
        self._plot_charts(data)

        self.statusBar().showMessage(
            f"✅ Otsu selesai  |  t* = {data['threshold']}  |  "
            f"Waktu: {data['compute_time']*1000:.1f} ms  |  "
            f"Piksel putih: {data['n_white']/data['n_pixels']*100:.1f}%"
        )

    def _on_error(self, msg):
        self.progress_bar.setFormat("Error!")
        self.log_text.append(f"\n❌ ERROR: {msg}")
        self.statusBar().showMessage(f"❌ Error: {msg}")

    # ── CHARTS ────────────────────────────────────────────────────────────
    def _reset_charts(self):
        self.canvas_hist.fig.clf()
        self.canvas_hist.draw()

    def _plot_charts(self, data):
        fig = self.canvas_hist.fig
        fig.clf()
        fig.patch.set_facecolor('#1e1e2e')

        gs = fig.add_gridspec(1, 2, hspace=0.4, wspace=0.35,
                              left=0.06, right=0.97, top=0.90, bottom=0.18)

        t_star = data['threshold']
        t_used = data['threshold_used']
        hist   = data['histogram']
        bv     = data['between_var']
        wv     = data['within_var']

        ax_colors = {'bg': '#1e1e2e', 'text': '#cdd6f4',
                     'blue': '#89b4fa', 'green': '#a6e3a1',
                     'red': '#f38ba8', 'yellow': '#f9e2af',
                     'grid': '#313244'}

        def style_ax(ax, title):
            ax.set_facecolor(ax_colors['bg'])
            ax.tick_params(colors=ax_colors['text'], labelsize=8)
            ax.set_title(title, color=ax_colors['blue'], fontsize=10, fontweight='bold', pad=8)
            for spine in ax.spines.values():
                spine.set_color('#45475a')

        # ── Plot 1: Histogram ──────────────────────────────────────────────
        ax1 = fig.add_subplot(gs[0])
        x = np.arange(256)
        ax1.bar(x[:t_used+1], hist[:t_used+1], color='#89b4fa', alpha=0.7,
                width=1.0, label='Kelas 0 (BG)')
        ax1.bar(x[t_used+1:], hist[t_used+1:], color='#a6e3a1', alpha=0.7,
                width=1.0, label='Kelas 1 (FG)')
        ax1.axvline(x=t_used, color='#f38ba8', linewidth=2,
                    linestyle='--', label=f't* = {t_star}')
        if t_used != t_star:
            ax1.axvline(x=t_star, color='#f9e2af', linewidth=1.5,
                        linestyle=':', label=f't Otsu = {t_star}')
        style_ax(ax1, "Histogram Intensitas Piksel")
        ax1.set_xlabel("Intensitas (0–255)", color=ax_colors['text'], fontsize=8)
        ax1.set_ylabel("Frekuensi", color=ax_colors['text'], fontsize=8)
        ax1.legend(fontsize=7, facecolor='#313244', edgecolor='#45475a',
                   labelcolor='white', loc='upper right')

        # ── Plot 2: Between-Class Variance ────────────────────────────────
        ax2 = fig.add_subplot(gs[1])
        ax2.plot(x, bv, color='#cba6f7', linewidth=1.5, label='σ²_B(t)')
        ax2.axvline(x=t_used, color='#f38ba8', linewidth=2,
                    linestyle='--', label=f't* = {t_star}')
        ax2.scatter([t_star], [bv[t_star]], color='#f38ba8', s=80, zorder=5)
        style_ax(ax2, "Between-Class Variance  σ²_B(t)")
        ax2.set_xlabel("Threshold  t", color=ax_colors['text'], fontsize=8)
        ax2.set_ylabel("σ²_B(t)", color=ax_colors['text'], fontsize=8)
        ax2.legend(fontsize=7, facecolor='#313244', edgecolor='#45475a',
                   labelcolor='white')

        self.canvas_hist.draw()

    # ── IMAGE DISPLAY ─────────────────────────────────────────────────────
    def _show_image(self, panel, img_array, color=False):
        lbl = panel._img_label
        lbl_w = max(lbl.width(), 180)
        lbl_h = max(lbl.height(), 160)

        if color:
            h, w, c = img_array.shape
            qimg = QImage(img_array.tobytes(), w, h, w * c, QImage.Format_RGB888)
        else:
            h, w = img_array.shape
            qimg = QImage(img_array.tobytes(), w, h, w, QImage.Format_Grayscale8)

        pix = QPixmap.fromImage(qimg).scaled(
            lbl_w - 8, lbl_h - 8, Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        lbl.setPixmap(pix)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # Refresh images on resize
        if self.original_image is not None:
            self._show_image(self.panel_orig, self.original_image, color=True)
            self._show_image(self.panel_gray, self.gray_image)
        if self.result_data is not None:
            self._show_image(self.panel_binary, self.result_data['binary_image'])

    # ── SAVE RESULT ───────────────────────────────────────────────────────
    def save_result(self):
        if self.result_data is None:
            self.statusBar().showMessage("⚠ Belum ada hasil untuk disimpan.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Simpan Citra Biner", "hasil_otsu.png",
            "PNG Image (*.png);;JPEG Image (*.jpg)"
        )
        if path:
            cv2.imwrite(path, self.result_data['binary_image'])
            self.statusBar().showMessage(f"✔ Gambar biner disimpan: {path}")

    # ── RESET ─────────────────────────────────────────────────────────────
    def reset_all(self):
        self.original_image  = None
        self.gray_image      = None
        self.result_data     = None
        for panel in [self.panel_orig, self.panel_gray, self.panel_binary]:
            panel._img_label.clear()
            panel._img_label.setText("[ Belum ada gambar ]")
        self.log_text.clear()
        self._reset_charts()
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("Siap")
        for lbl in self.stat_labels.values():
            lbl.setText("—")
        self.statusBar().showMessage("🔄 Aplikasi direset. Buka gambar baru untuk memulai.")


# ─────────────────────────────────────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────
def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    # Palette
    palette = QPalette()
    palette.setColor(QPalette.Window,          QColor("#1e1e2e"))
    palette.setColor(QPalette.WindowText,      QColor("#cdd6f4"))
    palette.setColor(QPalette.Base,            QColor("#181825"))
    palette.setColor(QPalette.AlternateBase,   QColor("#313244"))
    palette.setColor(QPalette.ToolTipBase,     QColor("#313244"))
    palette.setColor(QPalette.ToolTipText,     QColor("#cdd6f4"))
    palette.setColor(QPalette.Text,            QColor("#cdd6f4"))
    palette.setColor(QPalette.Button,          QColor("#313244"))
    palette.setColor(QPalette.ButtonText,      QColor("#cdd6f4"))
    palette.setColor(QPalette.BrightText,      QColor("#f38ba8"))
    palette.setColor(QPalette.Highlight,       QColor("#89b4fa"))
    palette.setColor(QPalette.HighlightedText, QColor("#1e1e2e"))
    app.setPalette(palette)

    window = OtsuThresholdingApp()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
