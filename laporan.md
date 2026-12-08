# Laporan — Pengenalan Gestur Berbasis MediaPipe Pose + Hands dan LSTM

**Notebook:** `Hand Gesture Recognition (1).ipynb`
**Proyek:** Visikom_PoseRecog — *Workshop on Machine Learning for Assistive Technology*
**Lingkungan kerja:** Python 3.11.9 (`.venv`), MediaPipe 0.10.21, TensorFlow 2.18.1
**Tanggal laporan:** 9 Desember 2026

---

## Step 1 — Persiapan Lingkungan Kerja (Environment)

![Struktur lingkungan kerja notebook](report_images/diagram_environment.png)

**Explain:**

Seluruh kode notebook dijalankan pada *virtual environment* `.venv` dengan Python 3.11.9. Versi pustaka dipilih secara tetap (*pinned*) agar saling kompatibel:

- `mediapipe==0.10.21` — satu-satunya versi yang masih mendukung *legacy* **Solutions API** (`mp.solutions.pose`, `mp.solutions.hands`); API ini dihapus mulai versi 0.10.30.
- `tensorflow==2.18.*` — dicocokkan dengan versi `protobuf` yang dibutuhkan MediaPipe; `ml_dtypes` dan `numpy<2` mencegah error `module 'ml_dtypes' has no attribute 'float8_e3m4'`.
- OpenCV terpasang otomatis bersama MediaPipe (`opencv-contrib-python`), sehingga `opencv-python` tidak boleh dipasang terpisah.
- `scikit-learn` dan `pygame` dipasang untuk pemisahan data latih/uji dan antarmuka menu aplikasi.

Pada praktiknya, dua masalah ketergantungan ditemui dan diselesaikan: `ModuleNotFoundError: No module named 'pygame'` dan `No module named 'sklearn'`, yang diperbaiki dengan memasang `pygame 2.6.1` dan `scikit-learn 1.9.1` ke dalam `.venv` yang sama dengan kernel Jupyter, lalu me-restart kernel. Setelah itu seluruh import berhasil dan NumPy tetap pada versi 1.26.4 sehingga kompatibilitas TensorFlow terjaga.

---

## Step 2 — Konsep Gestur dan Alur Sistem Pengenalan Gestur

![Diagram alur pipeline pengenalan gestur](report_images/cell06_embedded.png)

**Explain:**

Gestur adalah gerakan tubuh yang disengaja untuk menyampaikan makna tertentu — bentuk komunikasi nonverbal yang tidak bergantung pada bahasa lisan/tulisan. Dalam computer vision, gerakan tubuh direpresentasikan sebagai **sekuens temporal** fitur pose (landmark 2D/3D, sudut sendi, atau trayektori sendi) lintas frame berturut-turut.

Pipeline pengenalan gestur pada notebook ini terdiri atas empat tahap:

1. **Sequence of gesture images** — rangkaian citra dari webcam.
2. **Pose estimation** — deteksi landmark tubuh (*MediaPipe Pose*) dan tangan (*MediaPipe Hands*).
3. **Gesture feature extraction** — normalisasi dan penyusunan fitur 88 dimensi per frame.
4. **Gesture classification** — klasifikasi sekuens fitur oleh model LSTM menjadi kelas gestur (mis. *left, right, up, down, neutral*).

---

## Step 3 — Deteksi Pose dan Tangan dengan MediaPipe (Demo Webcam)

![Contoh kelas gestur left, right, up, down, neutral](report_images/cell07_embedded.png)

**Explain:**

Program demo (Section 4 notebook) membuka webcam, menjalankan **MediaPipe Pose** (33 landmark tubuh, `model_complexity=1`) dan **MediaPipe Hands** (maks. 2 tangan × 21 landmark) pada setiap frame, lalu menggambar kerangka tubuh dan tangan. Ciri penting implementasinya:

- Frame di-*flip* horizontal agar jendela tampil seperti **cermin**, sehingga interaksi pengguna terasa natural.
- Konversi BGR → RGB dilakukan sebelum `process()` karena MediaPipe memakai format RGB.
- Ambang deteksi/tracking 0.5 — kompromi kecepatan dan akurasi untuk penggunaan *real-time*.
- Program berhenti dengan tombol **ESC**; backend kamera `cv2.CAP_DSHOW` digunakan karena dijalankan di Windows.

---

## Step 4 — Ekstraksi Koordinat Landmark

![Landmark tangan MediaPipe: 21 titik dengan penomoran](report_images/cell09_embedded.png)

**Explain:**

Pada tahap ini (Section 5 notebook), koordinat 2D diekstrak dari keluaran MediaPipe. Landmark yang diberikan dalam koordinat ternormalisasi $(lm_x, lm_y) \in [0,1]$ dikonversi ke koordinat piksel:

$$
pixel_x = lm_x \times W, \qquad pixel_y = lm_y \times H
$$

dengan $W \times H$ ukuran frame, menghasilkan landmark tubuh $B_i$ dan landmark tangan $HL_i, HR_i$. Indeks yang penting untuk tahap berikutnya:

| Indeks | Landmark | Kegunaan |
|---|---|---|
| 0 (tangan) | *wrist/pergelangan* | titik asal translasi |
| 5 (tangan) | pangkal jari telunjuk | panjang referensi telapak |
| 11, 12 (tubuh) | bahu kiri & kanan | lebar bahu referensi $R$ |
| 15, 16 (tubuh) | pergelangan tangan kiri & kanan | ujung vektor lengan |

Cell ini mencetak koordinat seluruh 33 landmark tubuh dan 21 landmark per tangan untuk setiap frame — output yang tumbuh sangat cepat, sehingga cukup dijalankan beberapa detik.

---

## Step 5 — Ekstraksi dan Normalisasi Fitur 88 Dimensi

![Komposisi fitur 88 dimensi per frame](report_images/diagram_fitur88.png)

**Explain:**

Inti metode notebook (Section 3 & 6): setiap frame diringkas menjadi vektor fitur $F \in \mathbb{R}^{88}$ yang **invarian terhadap posisi tubuh dan jarak dari kamera**. Prosesnya:

**a) Fitur tangan — translasi + skala.** Untuk tiap tangan, landmark digeser agar pergelangan menjadi titik asal, lalu dibagi panjang telapak (jarak wrist–pangkal telunjuk):

$$
HL' = \frac{HL - HL_0}{\|HL_5 - HL_0\|_2}, \qquad HR' = \frac{HR - HR_0}{\|HR_5 - HR_0\|_2}
$$

masing-masing berukuran $21 \times 2$ → **42 nilai** per tangan.

**b) Fitur lengan — DL dan DR.** Vektor dari bahu ke pergelangan tangan pada sisi yang sama, dinormalisasi lebar bahu $R = \|B_{12} - B_{11}\|_2$:

$$
DL = \frac{B_{16} - B_{12}}{R} \ (\text{2 nilai}), \qquad DR = \frac{B_{15} - B_{11}}{R} \ (\text{2 nilai})
$$

**c) Gabungan:** $F = \mathrm{flatten}(HL') \,\Vert\, DL \,\Vert\, \mathrm{flatten}(HR') \,\Vert\, DR$ → $42 + 2 + 42 + 2 = \mathbf{88}$ dimensi.

Aturan penting: jika sebuah tangan tidak terdeteksi (atau panjang referensinya terlalu kecil), seluruh 42 nilai tangan tersebut diisi **nol** — sehingga jumlah fitur selalu konsisten antarframe. Catatan penamaan: karena frame dicerminkan sementara MediaPipe Pose memberi nama sisi pada citra tak tercermin, $DL$ dan $HL'$ keduanya menggambarkan sisi **kiri** pengguna.

Fungsi `extract_features()` diuji lewat demo webcam yang mencetak 8 nilai pertama $F$ setiap frame.

---

## Step 6 — Akuisisi Dataset Gestur melalui Webcam

![Contoh frame hasil rekaman kelas A (dari DirSimpan)](report_images/sample_A_01.jpg)

![Variasi frame kelas A](report_images/sample_A_02.jpg)

**Explain:**

Fungsi `CreateDataset(dataset_dir, class_name, num_files)` merekam dataset gambar untuk satu kelas gestur dengan mesin status tiga fase:

1. **Countdown** (5 detik) — pengguna bersiap.
2. **Capture** — frame di-*flip* cermin, overlay landmark digambar ke jendela, dan frame asli disimpan sebagai JPEG terus-menerus sampai `num_files` tercapai.
3. **Finish** (3 detik) — hitung mundur sebelum jendela ditutup.

ESC dapat ditekan kapan pun untuk membatalkan. Setiap pemanggilan menghasilkan **satu sekuens** di folder `dataset_dir/class_name/<timestamp YYMMDDhhmmssms>/`.

**Hasil nyata pada laporan ini:** `CreateDataset("DirSimpan", "A", 60)` berhasil dijalankan dan menghasilkan sekuens `DirSimpan/A/261208232241955/` berisi **60 frame** (direkam 8 Desember 2026, ±23:22). Captur 60 frame hanya memakan waktu beberapa detik karena frame disimpan tanpa jeda.

---

## Step 7 — Pemuatan Dataset (LoadDataset)

![Struktur direktori dataset dan keluaran LoadDataset](report_images/diagram_dataset.png)

**Explain:**

`LoadDataset(dataset_dir, class_list)` membaca struktur direktori hasil `CreateDataset` dan membangun dataset level-sekuens:

- Setiap subfolder bertimestamp dalam satu kelas diperlakukan sebagai **satu sekuens gerakan**.
- Setiap citra dalam sekuens dimuat, diolah `draw_landmarks()` + `extract_features()` menjadi vektor 88-D, lalu disusun bertumpuk menjadi matriks sekuens $(T_k, 88)$.
- Keluaran: `LX` — array berisi N sekuens fitur; `Ly` — matriks label *one-hot* $(N, M)$ dengan M jumlah kelas.

Sebagai contoh pada notebook, `class_list = ["A"]` menghasilkan 1 sekuens dengan bentuk `LX[0] = (60, 88)` dan `Ly = (1, 1)`.

---

## Step 8 — Arsitektur Model Deep Learning (LSTM)

![Arsitektur model LSTM dua tumpukan](report_images/diagram_lstm.png)

**Explain:**

Pengklasifikasi memakai **stacked LSTM (Long Short-Term Memory)** — arsitektur RNN dengan gerbang memori yang mampu menyimpan/membuang informasi selektif, sehingga menangkap dependensi temporal jangka pendek maupun panjang pada sekuens fitur gestur:

| No | Layer | Konfigurasi | Keluaran |
|---|---|---|---|
| 1 | Input | `(NumFrames, 88)` | sekuens fitur per frame |
| 2 | LSTM_1 | 128 unit, `return_sequences=True` | `(NumFrames, 128)` |
| 3 | Dropout_1 | 0.3 | regularisasi |
| 4 | LSTM_2 | 64 unit, `return_sequences=True` | `(NumFrames, 64)` |
| 5 | Dropout_2 | 0.3 | regularisasi |
| 6 | Dense | `NClass`, aktivasi softmax | probabilitas kelas **per frame** |

- **LSTM pertama (128 unit)** mempelajari pola temporal tingkat rendah (dinamika antarframe lokal) dan menyandikannya ke representasi berdimensi lebih tinggi.
- **LSTM kedua (64 unit)** merangkum representasi tersebut menjadi pola temporal tingkat tinggi.
- **Dropout 0.3** mencegah overfitting pada dataset kecil.
- Output softmax dihitung **per time step**, sehingga status klasikasi dapat dipantau sepanjang sekuens.

---

## Step 9 — Program Lengkap: Menu Pygame, Training, dan Klasifikasi Real-Time

![Menu utama program lengkap (Pygame)](report_images/cell27_embedded.png)

![Menu program lengkap — tahap pelatihan model](report_images/cell28_embedded.png)

![Menu program lengkap — klasifikasi real-time](report_images/cell29_embedded.png)

**Explain:**

Cell terakhir notebook adalah program **mandiri** (tidak bergantung cell sebelumnya) yang menggabungkan seluruh tahap ke dalam satu antarmuka menu Pygame:

| Tombol | Menu | Fungsi |
|---|---|---|
| `1` | Capture dataset | Pilih kelas dengan tombol angka; satu rekaman = satu sekuens 90 frame (`SEQUENCE_LENGTH_T = 90`), disimpan `.jpg` + `.csv` (88 fitur) di `ImageData/<class>/<timestamp>/` |
| `2` | Train LSTM model | Memuat seluruh sekuens, melatih LSTM selama 30 epoch, menampilkan progres (epoch/loss/akurasi via callback), model disimpan `lstm_gesture_model.h5` |
| `3` | Edit classes | Tambah kelas (`+`) / hapus kelas terakhir (`DEL`), daftar kelas disimpan di `classes.txt` |
| `4` | Live classification | Mengklasifikasi 90 frame terakhir dari webcam setiap 5 frame |
| `5`/ESC | Quit | Keluar |

Alur kerja yang dianjurkan: sunting daftar kelas → rekam **minimal 5 sekuens per kelas** → latih → klasifikasi real-time. Pelatihan dijalankan pada *thread* terpisah sehingga jendela Pygame tetap responsif menampilkan status epoch, loss, akurasi, dan validasi.

---

## Result and Discussion

### Hasil

**1. Lingkungan kerja berfungsi penuh.** Seluruh pustaka terpasang dan terverifikasi di `.venv`: MediaPipe 0.10.21, TensorFlow 2.18.1, OpenCV, NumPy 1.26.4, scikit-learn 1.9.1, pygame 2.6.1. Dua masalah instalasi awal (`pygame`, `sklearn`) teratasi setelah paket dipasang ke environment kernel dan kernel di-restart.

**2. Akuisisi dataset berhasil.** Rekaman `CreateDataset("DirSimpan", "A", 60)` menghasilkan sekuens 60 frame yang utuh di `DirSimpan/A/261208232241955/` — pipeline webcam → flip cermin → penyimpanan JPEG berjalan stabil.

**3. Validasi pendamping dari notebook CNN (`H23PoseMediaPipe new.ipynb`, proyek yang sama).** Sebagai bukti ujung-ke-ujung bahwa alur "dataset → training → klasifikasi real-time" bekerja, notebook pendamping melatih CNN pada 40 citra tangan (20 kelas *Left*, 20 kelas *Right*) selama 10 epoch dengan hasil:

| Epoch | Akurasi latih | Loss |
|---|---|---|
| 1 | 0.2000 | 0.6587 |
| 2 | 1.0000 | 0.1043 |
| 3 | 1.0000 | 7.50e-04 |
| 4 | 1.0000 | 6.79e-07 |

Model tersimpan sebagai `Weight.h5` (≈180 KB) dan berhasil dimuat kembali untuk klasifikasi real-time dari webcam.

### Diskusi

- **Normalisasi adalah kunci.** Translasi (wrist sebagai asal) + pembagian panjang referensi membuat fitur tidak bergantung di mana tangan berada dan seberapa jauh dari kamera; normalisasi lebar bahu $R$ berperan sama untuk vektor lengan. Tanpa ini, model akan menghafal posisi tubuh, bukan bentuk gerakan.
- **Label sisi terbalik karena efek cermin.** Frame dicerminkan sementara MediaPipe Pose menamai sisi tubuh pada citra tak tercermin, sehingga landmark "right" justru milik sisi kiri pengguna. Konsisten asalkan aturan sama dipakai saat training dan inferensi.
- **Akurasi 1.0 harus dibaca hati-hati.** Pada eksperimen pendamping, dataset hanya 2 kelas × 20 citra tanpa data uji terpisah, sehingga akurasi tersebut adalah akurasi *latih* — indikatif kecocokan fitur, bukan generalisasi. Pada program LSTM, jika total sekuens < 10 (atau 20% data < jumlah kelas), data training dipakai juga untuk validasi sehingga `val_acc` bukan skor validasi sesungguhnya. Dengan 6 kelas, minimal 5 sekuens/kelas (30 total) diperlukan agar split 80/20 menjadi nyata.
- **Kondisi terkini proyek:** baru 1 kelas ("A") dengan 1 sekuens (60 frame) yang terekam pada pipeline LSTM, sehingga pelatihan multi-kelas yang bermakna belum dapat dilakukan. Struktur program, fitur, dan model sudah siap; yang dibutuhkan adalah penambahan data.
- **Keterbatasan teknis:** MediaPipe Solutions API bersifat *legacy* (wajib versi ≤ 0.10.21, Python 3.9–3.12); format penyimpanan model `.h5` sudah dianggap legacy oleh Keras (disarankan `.keras`); program kamera mensyaratkan dijalankan di komputer lokal (bukan Colab) karena membuka jendela `cv2.imshow`/Pygame.

---

## Conclusion

Notebook `Hand Gesture Recognition (1).ipynb` mengimplementasikan pipeline pengenalan gestur yang lengkap dan dapat dijalankan: **webcam → deteksi landmark MediaPipe Pose + Hands → ekstraksi fitur 88-D ternormalisasi → dataset sekuens → klasifikasi LSTM dua tumpukan → aplikasi menu Pygame** (rekam data, training, edit kelas, klasifikasi real-time).

Dari sisi hasil: lingkungan kerja berjalan stabil setelah dua masalah dependensi diselesaikan; akuisisi dataset terbukti berhasil (sekuens 60 frame kelas A); dan alur end-to-end divalidasi oleh eksperimen pendamping berbasis CNN yang mencapai akurasi latih 1.0 pada 2 kelas dan tersimpan sebagai `Weight.h5` untuk klasifikasi real-time.

Saran pengembangan selanjutnya: (1) merekam minimal 5 sekuens per kelas untuk beberapa kelas gestur agar split train/validasi 80/20 menjadi nyata; (2) menambah variasi rekaman (posisi, jarak, sudut, pencahayaan, orang berbeda) agar model generalis; (3) memantau metrik pada data uji terpisah, bukan hanya akurasi latih; (4) bermigrasi ke format `.keras` dan MediaPipe Tasks API ketika *legacy* Solutions API tidak lagi tersedia; serta (5) mengukur latensi inferensi per frame jika pipeline hendak dijalankan pada perangkat tepi (*edge device*).
