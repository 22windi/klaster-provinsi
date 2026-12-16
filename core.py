"""Logika inti pengelompokan provinsi (tanpa dependensi Streamlit agar mudah diuji).

Skema model (sesuai Laporan ETS dan Proposal Skripsi):
  S0 'kmeans' : K-Means langsung pada data terstandardisasi (baseline, Silhouette 0,8919 pada K=2)
  S1 'pca'    : log1p -> z-score -> PCA(1) -> K-Means
  S2 'ae'     : log1p -> z-score -> Autoencoder (2-8-4-1-4-8-2, 131 parameter) -> K-Means
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

SEED = 42
N_RESTART = 5
COL_PROV, COL_JK, COL_LK = "Provinsi", "Jumlah_Pencari_Kerja", "Jumlah_Lowongan_Kerja"
DATA_PATH = Path(__file__).parent / "data" / "dataset_bps_ketenagakerjaan_kmeans_2024.csv"
SCHEMES = {
    "kmeans": "K-Means langsung",
    "pca": "PCA + K-Means",
    "ae": "Autoencoder + K-Means",
}


# --------------------------------------------------------------------------- data
def load_bps() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Rapikan dan validasi data. Melempar ValueError dengan pesan yang jelas."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    lower = {c.lower(): c for c in df.columns}
    missing = [c for c in (COL_PROV, COL_JK, COL_LK) if c.lower() not in lower]
    if missing:
        raise ValueError(
            "Kolom wajib tidak ditemukan: " + ", ".join(missing)
            + f". Kolom yang dibutuhkan: {COL_PROV}, {COL_JK}, {COL_LK}."
        )
    df = df.rename(columns={lower[c.lower()]: c for c in (COL_PROV, COL_JK, COL_LK)})
    df = df[[COL_PROV, COL_JK, COL_LK]]
    df[COL_PROV] = df[COL_PROV].astype(str).str.strip()
    # baris total nasional tidak ikut dikelompokkan
    df = df[~df[COL_PROV].str.lower().isin({"indonesia", "total", "nasional", "jumlah"})]
    for c in (COL_JK, COL_LK):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    n0 = len(df)
    df = df.dropna()
    if (df[[COL_JK, COL_LK]] < 0).any().any():
        raise ValueError("Nilai pencari kerja/lowongan tidak boleh negatif.")
    if df[COL_PROV].duplicated().any():
        raise ValueError("Terdapat nama provinsi ganda pada berkas.")
    if len(df) < 8:
        raise ValueError(f"Data terlalu sedikit ({len(df)} baris valid); minimal 8 baris.")
    df.attrs["dropped_rows"] = n0 - len(df)
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------- autoencoder
class TinyAutoencoder:
    """Autoencoder fully connected kecil (NumPy + Adam), arsitektur simetris.

    Skenario A pada Tabel 3.4 ETS: 2 -> 8 -> 4 -> 1 -> 4 -> 8 -> 2 (131 parameter).
    Aktivasi ReLU pada lapisan tersembunyi; bottleneck dan output linear; loss MSE.
    """

    def __init__(self, sizes=(2, 8, 4, 1, 4, 8, 2), lr=1e-3, seed=SEED):
        self.sizes, self.lr = sizes, lr
        rng = np.random.default_rng(seed)
        self.W = [rng.normal(0, np.sqrt(2.0 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
        self.m = [np.zeros_like(p) for p in self.W + self.b]
        self.v = [np.zeros_like(p) for p in self.W + self.b]
        self.t = 0
        self.bottleneck = sizes.index(min(sizes))  # indeks lapisan bottleneck

    @property
    def n_params(self) -> int:
        return int(sum(w.size for w in self.W) + sum(b.size for b in self.b))

    def _forward(self, X):
        acts, A = [X], X
        last = len(self.W) - 1
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            Z = A @ W + b
            # hidden = ReLU; bottleneck (indeks bottleneck-1) & output = linear
            A = Z if i in (self.bottleneck - 1, last) else np.maximum(Z, 0)
            acts.append(A)
        return acts

    def encode(self, X):
        return self._forward(X)[self.bottleneck]

    def reconstruct(self, X):
        return self._forward(X)[-1]

    def mse(self, X):
        return float(np.mean((self.reconstruct(X) - X) ** 2))

    def _step(self, X):
        acts = self._forward(X)
        n = X.shape[0]
        delta = 2.0 * (acts[-1] - X) / (n * X.shape[1])
        gW, gb = [None] * len(self.W), [None] * len(self.W)
        for i in range(len(self.W) - 1, -1, -1):
            gW[i], gb[i] = acts[i].T @ delta, delta.sum(0)
            if i > 0:
                delta = delta @ self.W[i].T
                if (i - 1) not in (self.bottleneck - 1,):  # turunan ReLU pada lapisan tersembunyi
                    delta = delta * (acts[i] > 0)
        params, grads = self.W + self.b, gW + gb
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for j, (p, g) in enumerate(zip(params, grads)):
            self.m[j] = b1 * self.m[j] + (1 - b1) * g
            self.v[j] = b2 * self.v[j] + (1 - b2) * g * g
            mh, vh = self.m[j] / (1 - b1 ** self.t), self.v[j] / (1 - b2 ** self.t)
            p -= self.lr * mh / (np.sqrt(vh) + eps)

    def fit(self, Xtr, Xval, epochs=300, batch=8, patience=20, seed=SEED):
        rng = np.random.default_rng(seed)
        best, best_state, wait = np.inf, None, 0
        hist = {"train": [], "val": []}
        for _ in range(epochs):
            idx = rng.permutation(len(Xtr))
            for s in range(0, len(Xtr), batch):
                self._step(Xtr[idx[s:s + batch]])
            tr, va = self.mse(Xtr), self.mse(Xval)
            hist["train"].append(tr)
            hist["val"].append(va)
            if va < best - 1e-6:
                best, wait = va, 0
                best_state = ([w.copy() for w in self.W], [b.copy() for b in self.b])
            else:
                wait += 1
                if wait >= patience:
                    break
        if best_state:  # pulihkan bobot terbaik (early stopping)
            self.W, self.b = best_state
        return hist


# --------------------------------------------------------------------------- pipeline
@dataclass
class Result:
    table: pd.DataFrame
    scheme: str
    k: int
    silhouette: float | None
    inertia: float
    sizes: dict
    recon_mse_val: float | None = None
    epochs_run: int | None = None
    notes: list = field(default_factory=list)


def _relabel(labels: np.ndarray, volume: np.ndarray) -> np.ndarray:
    """Klaster 0 = klaster dengan rata-rata pencari kerja terbesar, dst."""
    order = sorted(set(labels), key=lambda c: -volume[labels == c].mean())
    mapping = {old: new for new, old in enumerate(order)}
    return np.array([mapping[x] for x in labels])


def run_clustering(df: pd.DataFrame, scheme: str, k: int) -> Result:
    if scheme not in SCHEMES:
        raise ValueError(f"Skema tidak dikenal: {scheme}")
    n = len(df)
    if not 2 <= k < n:
        raise ValueError(f"K harus di antara 2 dan {n - 1}.")
    raw = df[[COL_JK, COL_LK]].to_numpy(float)
    notes, mse_val, epochs = [], None, None

    if scheme == "kmeans":
        space = StandardScaler().fit_transform(raw)
    else:
        logx = np.log1p(raw)
        rng = np.random.default_rng(SEED)
        perm = rng.permutation(n)
        n_val = max(2, round(0.2 * n))
        val_idx, tr_idx = perm[:n_val], perm[n_val:]
        scaler = StandardScaler().fit(logx[tr_idx])  # fit hanya pada data latih (cegah leakage)
        Z = scaler.transform(logx)
        Ztr, Zval = Z[tr_idx], Z[val_idx]
        if scheme == "pca":
            pca = PCA(n_components=1, random_state=SEED).fit(Ztr)
            space = pca.transform(Z)
            mse_val = float(np.mean((pca.inverse_transform(pca.transform(Zval)) - Zval) ** 2))
            notes.append("Skema PCA memakai log1p lalu z-score, dimensi laten 1.")
        else:
            # Inisialisasi acak pada jaringan sekecil ini kadang menghasilkan unit ReLU mati
            # (jaringan hanya menebak rata-rata). Maka dilatih N_RESTART inisialisasi berbeda
            # dan dipilih yang galat rekonstruksi DATA LATIH-nya terkecil (data validasi tidak
            # dipakai untuk memilih, agar tidak terjadi kebocoran).
            cands = []
            for r in range(N_RESTART):
                m = TinyAutoencoder(seed=SEED + r)
                h = m.fit(Ztr, Zval, seed=SEED + r)
                cands.append((m.mse(Ztr), r, m, h))
            _, best_r, ae, hist = min(cands, key=lambda c: c[0])
            space = ae.encode(Z)
            mse_val, epochs = ae.mse(Zval), len(hist["val"])
            notes.append(
                f"Autoencoder 2-8-4-1-4-8-2 ({ae.n_params} parameter) dilatih pada {len(tr_idx)} provinsi, "
                f"divalidasi pada {len(val_idx)} provinsi (hold-out 80:20, seed {SEED}); "
                f"dipilih 1 dari {N_RESTART} inisialisasi berdasarkan galat data latih."
            )
            if ae.mse(Ztr) > 0.5:
                notes.append("Peringatan: autoencoder belum konvergen (galat latih tinggi); hasil tidak andal.")

    km = KMeans(n_clusters=k, random_state=SEED, n_init=10).fit(space)
    labels = _relabel(km.labels_, raw[:, 0])
    sil = float(silhouette_score(space, labels)) if len(set(labels)) > 1 else None

    out = df.copy()
    out["Rasio_L_P"] = (out[COL_LK] / out[COL_JK].replace(0, np.nan)).round(2)
    out["Klaster"] = labels
    out = out.sort_values([ "Klaster", COL_JK], ascending=[True, False]).reset_index(drop=True)
    sizes = out["Klaster"].value_counts().sort_index().to_dict()
    if min(sizes.values()) == 1:
        notes.append("Ada klaster beranggota satu provinsi; klaster tersebut sebagian besar memisahkan pencilan.")
    return Result(out, scheme, k, sil, float(km.inertia_), sizes, mse_val, epochs, notes)


# --------------------------------------------------------------------------- ekspor
def to_excel(res: Result) -> bytes:
    t = res.table
    ringkas = (
        t.groupby("Klaster")
        .agg(Jumlah_Provinsi=(COL_PROV, "count"),
             Rata_Rata_Pencari_Kerja=(COL_JK, "mean"),
             Rata_Rata_Lowongan_Kerja=(COL_LK, "mean"),
             Anggota=(COL_PROV, lambda s: ", ".join(s)))
        .round(2).reset_index()
    )
    info = pd.DataFrame({
        "Keterangan": ["Skema", "K", "Silhouette Score", "Inertia", "MSE rekonstruksi validasi"],
        "Nilai": [SCHEMES[res.scheme], res.k,
                  None if res.silhouette is None else round(res.silhouette, 4),
                  round(res.inertia, 4),
                  None if res.recon_mse_val is None else round(res.recon_mse_val, 4)],
    })
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        t.to_excel(xw, sheet_name="Data_Cluster", index=False)
        ringkas.drop(columns="Anggota").to_excel(xw, sheet_name="Jumlah_Rata_Rata", index=False)
        ringkas[["Klaster", "Anggota"]].to_excel(xw, sheet_name="Anggota_Klaster", index=False)
        info.to_excel(xw, sheet_name="Metrik", index=False)
        for ws in xw.book.worksheets:
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width = min(
                    60, max(len(str(c.value or "")) for c in col) + 2)
    return buf.getvalue()
