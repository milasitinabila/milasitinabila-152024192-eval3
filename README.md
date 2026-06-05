# Otsu Thresholding – GUI dengan PyQt5
**Mata Kuliah:** IFB 206 Komputasi Paralel  
**Institut Teknologi Nasional (ITENAS) Bandung**  
**Semester Genap 2025/2026**

---

## 📁 Struktur File

```
otsu_thresholding_gui/
├── otsu_app.py        ← Aplikasi utama GUI (PyQt5)
├── otsu_core.py       ← Implementasi algoritma (CLI/verifikasi)
├── requirements.txt   ← Daftar dependensi Python
└── README.md          ← Dokumentasi ini
```

---

## ⚙ Instalasi

### 1. Prasyarat
- Python 3.8 atau lebih baru
- pip (Python package manager)

### 2. Install dependensi
```bash
pip install -r requirements.txt
```

Atau secara manual:
```bash
pip install PyQt5 numpy opencv-python matplotlib Pillow
```

### 3. Jalankan GUI
```bash
python otsu_app.py
```

### 4. Jalankan CLI (verifikasi algoritma)
```bash
# Dengan gambar tertentu:
python otsu_core.py path/ke/gambar.jpg

# Demo dengan gambar sintetis:
python otsu_core.py
```

---

## 🖥 Cara Menggunakan GUI

### Langkah-langkah:
1. **Buka Gambar** — Klik tombol `📂 Buka Gambar` atau tekan `Ctrl+O`  
   Format didukung: `.png`, `.jpg`, `.jpeg`, `.bmp`, `.tiff`, `.webp`

2. **Pilih Mode Threshold:**
   - **Otomatis (Otsu)** — Dicentang: nilai t\* dihitung otomatis
   - **Manual** — Hilangkan centang, geser slider atau isi nilai t (0–255)

3. **Proses** — Klik `⚡ Proses Otsu` atau tekan `Ctrl+R`

4. **Lihat Hasil:**
   - Panel kiri: statistik lengkap (t\*, σ²_B, ω, μ, dll.)
   - Panel tengah: tiga panel gambar (asli / grayscale / biner)
   - Tab "Histogram & Variance": grafik distribusi dan σ²_B(t)
   - Tab "Log Komputasi": detail step-by-step proses

5. **Simpan** — Klik `💾 Simpan Hasil` atau `Ctrl+S` untuk menyimpan citra biner

---

## 🔬 Penjelasan Algoritma Otsu (Step by Step)

### Tujuan
Secara otomatis mencari nilai ambang batas (threshold) **t\*** paling optimal untuk memisahkan piksel objek (foreground) dari latar belakang (background) berdasarkan statistik histogram citra.

---

### Step 1 – Load & Konversi ke Grayscale
```
Citra RGB  →  Citra Grayscale (1 channel, nilai 0–255)
```
Setiap piksel memiliki satu nilai intensitas I ∈ {0, 1, ..., 255}.

---

### Step 2 – Hitung Histogram
```python
hist[i] = jumlah piksel dengan intensitas i,   i = 0..255
```
Histogram menunjukkan distribusi intensitas. Citra ideal untuk Otsu memiliki **histogram bimodal** (dua puncak = dua kelas tegas).

---

### Step 3 – Normalisasi → Probabilitas
```
p(i) = hist[i] / N_total_piksel
```
Sehingga Σ p(i) = 1 (distribusi probabilitas).

---

### Step 4 – Iterasi Setiap Nilai Threshold t (0–255)
Untuk setiap t, piksel dibagi menjadi dua kelas:

| Kelas | Piksel | Bobot | Mean |
|-------|--------|-------|------|
| **Kelas 0** (BG) | intensitas ≤ t | ω₀(t) = Σ p(i), i=0..t | μ₀ = Σ i·p(i)/ω₀ |
| **Kelas 1** (FG) | intensitas > t | ω₁(t) = Σ p(i), i=t+1..255 | μ₁ = Σ i·p(i)/ω₁ |

**Between-Class Variance** (yang dimaksimalkan):
```
σ²_B(t) = ω₀(t) · ω₁(t) · (μ₀(t) - μ₁(t))²
```

**Within-Class Variance** (yang diminimalkan, ekuivalen):
```
σ²_w(t) = ω₀(t)·σ²₀(t) + ω₁(t)·σ²₁(t)
```

Kedua pendekatan menghasilkan **threshold yang identik** karena:
```
σ²_Total = σ²_B(t) + σ²_w(t) = konstan
```
Maka memaksimalkan σ²_B ≡ meminimalkan σ²_w.

---

### Step 5 – Pilih t\* Optimal
```
t* = argmax_t [ σ²_B(t) ]
```

---

### Step 6 – Terapkan Threshold → Citra Biner
```python
biner[y][x] = 255  jika gray[y][x] >= t*
biner[y][x] = 0    jika gray[y][x] <  t*
```

---

## 📐 Rumus Lengkap

```
Given:
  N   = total piksel
  p(i)= hist[i] / N

For each threshold t ∈ {0, 1, ..., 255}:

  ω₀(t) = Σᵢ₌₀ᵗ    p(i)
  ω₁(t) = Σᵢ₌ₜ₊₁²⁵⁵ p(i)  =  1 - ω₀(t)

  μ₀(t) = [Σᵢ₌₀ᵗ    i·p(i)] / ω₀(t)
  μ₁(t) = [Σᵢ₌ₜ₊₁²⁵⁵ i·p(i)] / ω₁(t)

  σ²_B(t) = ω₀(t)·ω₁(t)·[μ₀(t) - μ₁(t)]²

Optimal threshold:
  t* = arg max { σ²_B(t) }
           t
```

---

## 📊 Output GUI

| Elemen | Deskripsi |
|--------|-----------|
| Citra Asli | Gambar input RGB asli |
| Citra Grayscale | Konversi ke 1 channel |
| Citra Biner | Hasil Otsu: hitam/putih |
| Histogram | Distribusi intensitas dengan pemisah t\* |
| σ²_B(t) Chart | Kurva Between-Class Variance semua t |
| Statistik Panel | t\*, σ²_B maks, ω₀/ω₁, μ₀/μ₁, dll. |
| Log Komputasi | Detail step-by-step dengan nilai numerik |

---

## 🧪 Verifikasi Silang
Program `otsu_core.py` membandingkan hasil implementasi manual dengan `cv2.threshold(..., cv2.THRESH_OTSU)`. Hasil seharusnya **identik** atau selisih 1 (karena perbedaan floor/ceil di berbagai implementasi).

---

## 👥 Informasi Kelompok
> Isi bagian ini dengan nama anggota kelompok sebelum dikumpulkan.

| No | Nama | NIM |
|----|------|-----|
| 1  |      |     |
| 2  |      |     |
| 3  |      |     |
| 4  |      |     |

**Dosen:** Lisa Kristiana, Ph.D  
**Tanggal Evaluasi:** 4 Juni 2026
