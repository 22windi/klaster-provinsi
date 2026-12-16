# Pengelompokan Provinsi Berdasarkan Pencari Kerja dan Lowongan Kerja (BPS 2024)

Prototipe aplikasi untuk **Laporan ETS Deep Learning** dan **Proposal Skripsi**
Windi Nugraeni (202310715286), Informatika, Universitas Bhayangkara Jakarta Raya.
Antarmuka mengikuti wireframe Lampiran G (Subbab 3.7).

## Fitur
- Sumber data: data BPS 2024 bawaan (38 provinsi) atau unggah CSV
  (kolom `Provinsi`, `Jumlah_Pencari_Kerja`, `Jumlah_Lowongan_Kerja`).
- Tiga skema model: K-Means langsung (S0), PCA + K-Means (S1), Autoencoder + K-Means (S2).
- K = 2 sampai 6; diagram sebar skala symlog; Silhouette Score, inertia, jumlah anggota klaster;
  tabel keanggotaan; unduh `.xlsx`; catatan keterbatasan data selalu tampil.

## Menjalankan lokal
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py                                   # http://localhost:8501
```

## Deployment
**A. Streamlit Community Cloud (gratis, paling mudah)**
1. Unggah folder ini ke repositori GitHub (berkas `app.py`, `core.py`, `requirements.txt`, folder `data/`).
2. Buka https://share.streamlit.io, masuk dengan GitHub, klik *Create app*.
3. Pilih repositori, branch `main`, *Main file path* `app.py`, lalu *Deploy*.

**B. Docker (VPS/Cloud Run/Railway/Render)**
```bash
docker build -t klaster-provinsi .
docker run -p 8501:8501 klaster-provinsi
```

**C. Hugging Face Spaces**: buat Space bertipe *Docker*, unggah seluruh berkas, dan set `app_port: 8501` pada README Space.

## Struktur
| Berkas | Fungsi |
|---|---|
| `app.py` | Antarmuka Streamlit |
| `core.py` | Validasi data, K-Means, PCA, autoencoder (NumPy), ekspor Excel |
| `data/dataset_bps_ketenagakerjaan_kmeans_2024.csv` | Data BPS 2024, 38 provinsi |

## Catatan metodologi (jujur sesuai laporan)
- **S0** mereproduksi hasil laporan: K = 2 memberi Silhouette 0,8919 dan inertia 12,7206; Jawa Barat dan Jawa Tengah menjadi klaster 0.
- **S1 dan S2** memakai log1p lalu z-score (scaler hanya di-fit pada data latih), hold-out 80:20 (seed 42), dimensi laten 1 (skenario A pada Tabel 3.4).
- **Autoencoder** 2-8-4-1-4-8-2 (131 parameter), ReLU, loss MSE, Adam lr 0,001, batch 8, maks 300 epoch, early stopping patience 20. Ditulis dengan NumPy agar ringan untuk deployment (tanpa TensorFlow/PyTorch). Karena inisialisasi acak pada jaringan sekecil ini kadang menghasilkan unit ReLU mati, dilatih 5 inisialisasi dan dipilih berdasarkan galat data **latih** (bukan validasi).
- Pada data bawaan, MSE rekonstruksi validasi autoencoder (sekitar 0,12) **tidak lebih baik** daripada PCA (sekitar 0,08). Menurut kriteria Subbab 3.6, autoencoder dalam kondisi ini belum memberi nilai tambah dan dilaporkan apa adanya.
- Silhouette dan inertia skema S1/S2 dihitung pada ruang laten, sehingga tidak sebanding langsung dengan S0.
- Skenario B (6 fitur: penempatan dan jenis kelamin) belum diolah, sesuai status ETS.
- Data agregat provinsi untuk satu tahun; hasil adalah gambaran awal, bukan dasar kebijakan final.
