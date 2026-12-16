"""Pengelompokan Provinsi Berdasarkan Pencari Kerja dan Lowongan Kerja (BPS 2024).

Prototipe aplikasi sesuai Lampiran G (wireframe) Laporan ETS Deep Learning dan Subbab 3.7:
  Pengaturan : sumber data, skema model, jumlah klaster K (2-6), tombol jalankan.
  Hasil      : diagram sebar (skala symlog), metrik evaluasi, tabel keanggotaan, unduh .xlsx.

Jalankan lokal :  streamlit run app.py
"""
import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import core

NAVY, AMBER, RED = "#1F3A5F", "#C8882A", "#B03A3A"
PALET = [RED, AMBER, NAVY, "#3C8D7A", "#7A5C99", "#8C8C8C"]

st.set_page_config(page_title="Pengelompokan Provinsi - BPS 2024", page_icon="📊", layout="wide")

st.markdown(
    f"""
    <style>
      .block-container {{padding-top: 0; max-width: 1300px;}}
      header[data-testid="stHeader"] {{display:none;}}
      .topbar {{background:{NAVY}; color:#fff; padding:18px 26px; margin:0 -4rem 18px -4rem;
                font-size:1.35rem; font-weight:700; font-family:Georgia,'Times New Roman',serif;}}
      section[data-testid="stSidebar"] {{background:#EEF1F8;}}
      section[data-testid="stSidebar"] h2, h3.hasil {{color:{NAVY}; font-family:Georgia,serif;}}
      div.stButton > button[kind="primary"] {{background:{AMBER}; border:0; color:#fff; font-weight:700;}}
      div.stButton > button[kind="primary"]:hover {{background:#a96f1c;}}
      .kartu {{border:2px solid {NAVY}; border-radius:4px; padding:14px 18px; background:#fff;}}
      .kartu h4 {{color:{NAVY}; margin:0 0 8px 0; text-align:center; font-family:Georgia,serif;}}
      .catatan {{border-left:4px solid {AMBER}; background:#FFF8EC; padding:8px 14px; font-size:.9rem;}}
    </style>
    <div class="topbar">Pengelompokan Provinsi Berdasarkan Pencari Kerja dan Lowongan Kerja (BPS 2024)</div>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def _bps() -> pd.DataFrame:
    return core.validate(core.load_bps())


@st.cache_data(show_spinner="Menjalankan pengelompokan...")
def _run(df: pd.DataFrame, scheme: str, k: int) -> core.Result:
    return core.run_clustering(df, scheme, k)


# ------------------------------------------------------------------ Pengaturan
with st.sidebar:
    st.header("Pengaturan")

    st.subheader("1. Sumber data")
    sumber = st.radio("Sumber data", ["Data BPS 2024", "Unggah CSV"], label_visibility="collapsed")
    data, err = None, None
    if sumber == "Data BPS 2024":
        data = _bps()
    else:
        up = st.file_uploader("Berkas CSV", type="csv", label_visibility="collapsed")
        st.caption("Kolom wajib: Provinsi, Jumlah_Pencari_Kerja, Jumlah_Lowongan_Kerja")
        if up is not None:
            try:
                data = core.validate(pd.read_csv(io.BytesIO(up.getvalue())))
                if data.attrs.get("dropped_rows"):
                    st.warning(f"{data.attrs['dropped_rows']} baris dengan nilai kosong diabaikan.")
            except Exception as e:  # noqa: BLE001 - tampilkan pesan yang ramah
                err = str(e)

    st.subheader("2. Skema model")
    skema = st.radio("Skema model", list(core.SCHEMES), format_func=core.SCHEMES.get,
                     label_visibility="collapsed")

    st.subheader("3. Jumlah klaster (K)")
    k = st.select_slider("K", options=[2, 3, 4, 5, 6], value=2, label_visibility="collapsed")
    st.caption("Pilihan 2 sampai 6")

    if err:
        st.error(err)
    jalan = st.button("Jalankan pengelompokan", type="primary", width="stretch",
                      disabled=data is None)

if jalan and data is not None:
    try:
        st.session_state["res"] = _run(data, skema, k)
        st.session_state["n"] = len(data)
    except Exception as e:  # noqa: BLE001
        st.session_state.pop("res", None)
        st.error(f"Pengelompokan gagal: {e}")

# ------------------------------------------------------------------ Hasil
st.markdown("<h3 class='hasil'>Hasil</h3>", unsafe_allow_html=True)
res: core.Result | None = st.session_state.get("res")

if res is None:
    st.info("Pilih sumber data, skema model, dan K di panel kiri, lalu klik **Jalankan pengelompokan**.")
else:
    t = res.table
    kiri, kanan = st.columns([3, 2], gap="medium")

    with kiri:
        st.markdown("**Diagram sebar klaster** (skala symlog)")
        fig, ax = plt.subplots(figsize=(6.2, 4.2))
        for c in sorted(t["Klaster"].unique()):
            s = t[t["Klaster"] == c]
            ax.scatter(s[core.COL_JK], s[core.COL_LK], s=55, color=PALET[c % len(PALET)],
                       edgecolor="white", linewidth=.8, label=f"Klaster {c} ({len(s)})", zorder=3)
        # label provinsi terbesar, dengan posisi tersendiri agar tidak bertumpuk
        pos = {"Jawa Barat": (-8, 9, "right"), "Jawa Tengah": (0, -17, "center"),
               "Jawa Timur": (8, -12, "left"), "Banten": (8, -12, "left")}
        for _, r in t.nlargest(4, core.COL_JK).iterrows():
            dx, dy, ha = pos.get(r[core.COL_PROV], (6, 5, "left"))
            ax.annotate(r[core.COL_PROV], (r[core.COL_JK], r[core.COL_LK]), fontsize=7.5,
                        xytext=(dx, dy), textcoords="offset points", ha=ha, color=NAVY)
        ax.set_xscale("symlog", linthresh=1000)
        ax.set_yscale("symlog", linthresh=1000)
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
        ax.minorticks_off()
        ticks = [0, 1000, 10000, 100000]
        names = ["0", "1.000", "10.000", "100.000"]
        ax.set_xticks(ticks, names)
        ax.set_yticks(ticks, names)
        ax.set_xlabel("Jumlah pencari kerja")
        ax.set_ylabel("Jumlah lowongan kerja")
        ax.grid(alpha=.25, zorder=0)
        ax.legend(frameon=False, fontsize=8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    with kanan:
        sil = "tidak tersedia" if res.silhouette is None else f"{res.silhouette:.4f}".replace(".", ",")
        anggota = " | ".join(f"K{c}: {n}" for c, n in res.sizes.items())
        inertia = f"{res.inertia:.4f}".replace(".", ",")
        extra = ""
        if res.recon_mse_val is not None:
            extra = "<br>MSE rekonstruksi validasi : <b>" + f"{res.recon_mse_val:.4f}".replace(".", ",") + "</b>"
        st.markdown(
            f"""<div class="kartu"><h4>Metrik evaluasi</h4>
            Skema : <b>{core.SCHEMES[res.scheme]}</b> &nbsp;|&nbsp; K = <b>{res.k}</b><br>
            Silhouette Score : <b>{sil}</b><br>
            Inertia : <b>{inertia}</b><br>
            Jumlah anggota klaster : <b>{anggota}</b>{extra}</div>""",
            unsafe_allow_html=True,
        )
        if res.scheme != "kmeans":
            st.caption("Silhouette dan inertia pada skema ini dihitung pada ruang laten (1 dimensi), "
                       "sehingga tidak sebanding langsung dengan K-Means langsung.")
        for n in res.notes:
            st.caption(n)

        n = st.session_state.get("n", len(t))
        st.markdown(
            f"<div class='catatan'><b>Catatan keterbatasan data:</b> {n} provinsi, satu tahun (2024), "
            "hanya pencari kerja dan lowongan yang terdaftar. Provinsi pencilan (Jawa Barat, Jawa Tengah) "
            "memengaruhi hasil. Hasil merupakan gambaran awal, bukan dasar kebijakan final. "
            "Autoencoder bersifat eksploratif dan tidak diasumsikan lebih baik daripada K-Means atau PCA.</div>",
            unsafe_allow_html=True,
        )

    st.markdown("#### Tabel keanggotaan klaster")
    tampil = t.rename(columns={core.COL_PROV: "Provinsi", core.COL_JK: "Pencari kerja",
                               core.COL_LK: "Lowongan", "Rasio_L_P": "Rasio L/P"})
    st.dataframe(tampil, hide_index=True, width="stretch", height=360,
                 column_config={"Pencari kerja": st.column_config.NumberColumn(format="%d"),
                                "Lowongan": st.column_config.NumberColumn(format="%d")})
    st.download_button("Unduh .xlsx", core.to_excel(res),
                       file_name=f"Hasil_Clustering_{res.scheme}_K{res.k}.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
