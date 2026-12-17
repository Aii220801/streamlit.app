import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import math

st.set_page_config(
    page_title="K-Nearest Neighbors (K-NN) | Paradigma & Cara Kerja",
    page_icon="🤝",
    layout="wide",
)

# ---------- DATA ----------
@st.cache_data
def make_data(seed=7):
    rng = np.random.default_rng(seed)
    # Kelas A: "Disetujui" (cluster kiri-bawah)
    a = rng.normal(loc=[30, 35], scale=[7, 8], size=(12, 2))
    # Kelas B: "Ditolak" (cluster kanan-atas)
    b = rng.normal(loc=[65, 70], scale=[7, 8], size=(12, 2))
    # beberapa titik campuran biar menarik
    a2 = rng.normal(loc=[40, 50], scale=[4, 4], size=(3, 2))
    b2 = rng.normal(loc=[55, 55], scale=[4, 4], size=(3, 2))
    X = np.vstack([a, a2, b, b2])
    y = np.array(["Disetujui"] * 15 + ["Ditolak"] * 15)
    return X, y

X, y = make_data()
LABELS = ["Disetujui", "Ditolak"]
COLORS = {"Disetujui": "#2ecc71", "Ditolak": "#e74c3c"}
MARKERS = {"Disetujui": "o", "Ditolak": "s"}


def euclidean(p, q):
    return math.sqrt((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2)


def knn_predict(X, y, point, k):
    dists = []
    for i in range(len(X)):
        d = euclidean(point, X[i])
        dists.append((i, d, y[i], X[i][0], X[i][1]))
    dists.sort(key=lambda t: t[1])
    neighbors = dists[:k]
    votes = {"Disetujui": 0, "Ditolak": 0}
    for _, _, label, _, _ in neighbors:
        votes[label] += 1
    pred = max(votes, key=votes.get)
    # handle tie: pick the closer one
    if votes["Disetujui"] == votes["Ditolak"]:
        pred = neighbors[0][2]
    return pred, votes, neighbors, dists


# ---------- HEADER ----------
st.title("🤝 K-Nearest Neighbors (K-NN)")
st.caption(
    "Paradigma & Cara Kerja — Fokus Bagian 2.B: Analogi Tetangga Terdekat, Konsep Lokalitas, Lazy Learner, & Voting K-Terdekat"
)

st.markdown(
    """
Aplikasi ini menjelaskan **mekanisme *lazy learning***, **pengukuran jarak koordinat**, dan **peran nilai K**
dalam penetapan keputusan pada algoritma K-Nearest Neighbors (K-NN).
"""
)

# ---------- NAV ----------
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "📘 Konsep Inti",
        "📏 Jarak Koordinat",
        "🗳️ Peran Nilai K",
        "🔬 Simulasi Interaktif",
        "📋 Ringkasan & Komparasi",
    ]
)

# ========== TAB 1: KONSEP ==========
with tab1:
    colA, colB = st.columns([1.1, 1])
    with colA:
        st.header("Analogi Sederhana: Tetangga Terdekat")
        st.info(
            "“Jika ingin tahu karakter seseorang, lihatlah lima sahabat terdekatnya.”\n\n"
            "Saat Anda pindah ke perumahan baru dan ingin menebak apakah wilayah itu aman, "
            "Anda tidak perlu merumuskan teori sosiologi yang rumit; Anda cukup mengetuk pintu "
            "beberapa tetangga terdekat dan melihat **mayoritas** kondisi mereka."
        )
        st.markdown(
            """
**Intinya:** keputusan tentang sesuatu yang *baru* ditentukan oleh *lingkungan terdekatnya* —
bukan oleh rumus global yang dibuat di awal.
"""
        )

        st.header("Definisi Intuitif: Lazy Learner")
        st.markdown(
            r"""
K-NN tergolong ***lazy learner* (pembelajar santai)** karena:

1. **Saat "pelatihan"** — komputer **tidak membentuk rumus atau garis apa pun**.
   Ia hanya menyimpan seluruh data ke memori. (Tidak ada proses belajar yang berat.)
2. **Saat ada data baru masuk** — barulah komputer "bekerja":
   - mengukur **jarak koordinat** dari data baru ke *seluruh* data lama,
   - mencari sejumlah **$K$** data yang posisinya paling dekat,
   - mengambil **suara terbanyak (voting)** sebagai keputusan.

Karena pekerjaan beratnya ditunda sampai saat prediksi, K-NN disebut *lazy* (malas/santai).
"""
        )

    with colB:
        st.header("Lazy Learner vs Eager Learner")
        st.markdown(
            """
| Aspek | Lazy Learner (K-NN) | Eager Learner (mis. Logistic Regression) |
|---|---|---|
| Saat pelatihan | Hanya menyimpan data | Membangun model/rumus |
| Waktu pelatihan | Instan | Butuh proses optimasi |
| Saat prediksi | Hitung jarak ke semua data (berat) | Tinggal masukkan ke rumus (instan) |
| Model yang dihasilkan | Tidak ada model eksplisit | Ada persamaan/bobot |
| Adaptasi data baru | Tambah ke memori, langsung bisa | Perlu latih ulang (umumnya) |
"""
        )
        st.warning(
            "**Konsekuensi Lazy Learning:** Jika ada 5 juta data historis, setiap kali ada satu data baru masuk, "
            "komputer wajib menghitung jarak ke 5 juta data tersebut satu demi satu. "
            "Ini membuat K-NN **lambat dan rakus memori** saat digunakan pada data besar."
        )

    st.header("Konsep Lokalitas (Asumsi Data)")
    c1, c2 = st.columns(2)
    with c1:
        st.success(
            "**Kedekatan ruang (lokalitas):** data yang posisinya berdekatan diasumsikan memiliki "
            "karakteristik atau label yang serupa. Inilah fondasi mengapa \"tetangga\" bisa dipakai untuk menebak."
        )
    with c2:
        st.success(
            "**Skala setara:** semua fitur dianggap berdiri di atas sistem satuan yang setara. "
            "Jika tidak (mis. gaji jutaan vs umur puluhan), perhitungan jarak akan didominasi secara keliru "
            "oleh selisih gaji — sehingga perlu *normalisasi/standardisasi*."
        )

# ========== TAB 2: JARAK ==========
with tab2:
    st.header("Pengukuran Jarak Koordinat")
    st.markdown(
        """
Untuk menentukan siapa "tetangga terdekat", K-NN mengukur jarak antara titik data baru dengan setiap titik data lama.
Ukuran yang paling umum adalah **jarak Euclidean** (jarak garis lurus).
"""
    )

    st.subheader("Rumus Jarak Euclidean")
    st.latex(r"d(A, B) = \sqrt{(x_B - x_A)^2 + (y_B - y_A)^2}")
    st.markdown("Untuk lebih dari 2 fitur (dimensi), rumusnya diperluas:")
    st.latex(r"d(A, B) = \sqrt{\sum_{i=1}^{n} (B_i - A_i)^2}")

    st.subheader("Coba Hitung Jarak")
    st.markdown("Geser nilai koordinat untuk melihat bagaimana jarak berubah.")

    cc1, cc2, cc3 = st.columns(3)
    with cc1:
        st.markdown("**Titik Baru (A)**")
        ax = st.number_input("A: x₁ (mis. Umur)", value=30.0, step=1.0, key="ax")
        ay = st.number_input("A: y₁ (mis. Skor Kredit)", value=40.0, step=1.0, key="ay")
    with cc2:
        st.markdown("**Titik Data Lama (B)**")
        bx = st.number_input("B: x₂ (mis. Umur)", value=60.0, step=1.0, key="bx")
        by = st.number_input("B: y₂ (mis. Skor Kredit)", value=70.0, step=1.0, key="by")
    with cc3:
        dx = bx - ax
        dy = by - ay
        dist = math.sqrt(dx**2 + dy**2)
        st.markdown("**Hasil Perhitungan**")
        st.write(f"Selisih x: `{bx:g} - {ax:g} = {dx:g}`")
        st.write(f"Selisih y: `{by:g} - {ay:g} = {dy:g}`")
        st.latex(
            rf"d = \sqrt{{({dx:g})^2 + ({dy:g})^2}} = \sqrt{{{dx**2:g} + {dy**2:g}}} = \sqrt{{{dx**2 + dy**2:g}}}"
        )
        st.metric("Jarak Euclidean", f"{dist:.3f}")

    fig, axp = plt.subplots(figsize=(5.5, 4.5))
    axp.scatter([ax], [ay], color="#3498db", s=120, zorder=5, label="Titik Baru (A)")
    axp.scatter([bx], [by], color="#e67e22", s=120, zorder=5, label="Titik Data Lama (B)")
    axp.plot([ax, bx], [ay, by], "--", color="gray", linewidth=1.5)
    axp.annotate(
        f"d = {dist:.2f}",
        ((ax + bx) / 2, (ay + by) / 2),
        textcoords="offset points",
        xytext=(6, 6),
        fontsize=10,
    )
    axp.plot([ax, bx], [ay, ay], ":", color="#3498db", alpha=0.7)
    axp.plot([bx, bx], [ay, by], ":", color="#e67e22", alpha=0.7)
    axp.set_xlabel("Fitur 1 (x)")
    axp.set_ylabel("Fitur 2 (y)")
    axp.set_title("Visualisasi Jarak Euclidean")
    axp.legend()
    axp.grid(True, alpha=0.3)
    axp.set_aspect("equal", adjustable="box")
    st.pyplot(fig)
    plt.close(fig)

    st.info(
        "💡 **Mengapa skala penting?** Jika fitur 1 adalah gaji (jutaan) dan fitur 2 adalah umur (puluhan), "
        "selisih gaji akan mendominasi jarak sehingga umur hampir tidak berpengaruh. "
        "Solusinya: lakukan normalisasi/skala fitur sebelum menghitung jarak."
    )

# ========== TAB 3: PERAN K ==========
with tab3:
    st.header("Peran Nilai K dalam Penetapan Keputusan")
    st.markdown(
        r"""
Setelah jarak ke semua data dihitung, K-NN memilih **$K$** data dengan jarak paling kecil.
Lalu dilakukan **voting (suara terbanyak)**: kelas yang paling sering muncul di antara $K$ tetangga itulah yang menjadi keputusan.

Nilai $K$ adalah **parameter penting** yang kita tentukan sendiri (*hyperparameter*).
"""
    )

    col1, col2 = st.columns([1, 1])
    with col1:
        st.subheader("Bagaimana K memengaruhi keputusan?")
        st.markdown(
            """
- **$K$ terlalu kecil (mis. $K=1$)**  
  Keputusan sangat dipengaruhi oleh **satu tetangga terdekat saja**. 
  Jika tetangga itu kebetulan data pencilan/noise, keputusan jadi salah. Model menjadi *sangat sensitif* (mudah overfitting).

- **$K$ terlalu besar**  
  Keputusan dipengaruhi oleh **banyak tetangga**, termasuk yang jaraknya jauh dan tidak relevan. 
  Batas keputusan menjadi terlalu "umum" sehingga detail lokal hilang (underfitting).

- **$K$ yang pas**  
  Cukup banyak untuk meredam noise, tapi cukup kecil untuk tetap menangkap pola lokal.
"""
        )
        st.markdown("**Tips praktis:** pilih $K$ ganjil (untuk 2 kelas) agar mengurangi kemungkinan seri saat voting.")

    with col2:
        st.subheader("Ilustrasi efek K (titik contoh)")
        k_demo = st.slider("Pilih nilai K", min_value=1, max_value=15, value=3, step=1, key="k_demo")
        # fixed demo point
        demo_point = np.array([48.0, 52.0])
        pred, votes, neighbors, _ = knn_predict(X, y, demo_point, k_demo)

        fig2, ax2 = plt.subplots(figsize=(5.5, 4.5))
        for label in LABELS:
            mask = y == label
            ax2.scatter(X[mask, 0], X[mask, 1], c=COLORS[label], marker=MARKERS[label],
                        s=60, edgecolor="white", linewidth=0.6, label=f"Data: {label}", alpha=0.8)
        # highlight neighbors
        for idx, (i, d, lbl, nx, ny) in enumerate(neighbors):
            ax2.scatter([nx], [ny], facecolors="none", edgecolors="#f1c40f", s=180, linewidths=2, zorder=4)
            ax2.plot([demo_point[0], nx], [demo_point[1], ny], color="#f1c40f", alpha=0.4, linewidth=1)
        # circle radius = distance to farthest neighbor
        radius = neighbors[-1][1]
        circle = Circle((demo_point[0], demo_point[1]), radius, color="#3498db", fill=False,
                            linestyle="--", linewidth=1.5, alpha=0.7)
        ax2.add_patch(circle)
        ax2.scatter([demo_point[0]], [demo_point[1]], c=COLORS[pred], marker="*", s=260,
                    edgecolor="black", linewidth=1, zorder=6, label=f"Titik baru → {pred}")
        ax2.set_xlabel("Fitur 1 (mis. Umur)")
        ax2.set_ylabel("Fitur 2 (mis. Skor Kredit)")
        ax2.set_title(f"K = {k_demo} | Voting: Disetujui={votes['Disetujui']}, Ditolak={votes['Ditolak']}")
        ax2.legend(loc="lower right", fontsize=8)
        ax2.grid(True, alpha=0.3)
        ax2.set_xlim(10, 85)
        ax2.set_ylim(10, 95)
        st.pyplot(fig2)
        plt.close(fig2)

        if pred == "Disetujui":
            st.success(f"**Keputusan (K={k_demo}): Disetujui** — suara Disetujui {votes['Disetujui']} vs Ditolak {votes['Ditolak']}")
        else:
            st.error(f"**Keputusan (K={k_demo}): Ditolak** — suara Disetujui {votes['Disetujui']} vs Ditolak {votes['Ditolak']}")

    st.markdown("---")
    st.subheader("Apa yang terjadi saat K berubah? (contoh titik yang sama)")
    # show table of decisions across K
    demo_point = np.array([48.0, 52.0])
    rows = []
    for kk in [1, 3, 5, 7, 9, 11, 15]:
        p, v, _, _ = knn_predict(X, y, demo_point, kk)
        rows.append({"K": kk, "Suara Disetujui": v["Disetujui"], "Suara Ditolak": v["Ditolak"], "Keputusan": p})
    st.table(rows)
    st.caption("Perhatikan: untuk titik yang berada di area perbatasan, keputusan bisa berubah ketika K berubah. Inilah mengapa pemilihan K itu penting.")

# ========== TAB 4: SIMULASI ==========
with tab4:
    st.header("🔬 Simulasi Interaktif: Cara Kerja K-NN Langkah demi Langkah")
    st.markdown(
        """
Simulasi ini menunjukkan mekanisme K-NN secara utuh: **simpan data (lazy)** → **hitung jarak** → **pilih K tetangga terdekat** → **voting**.
Gunakan slider untuk mengubah posisi data baru dan nilai K.
"""
    )

    left, right = st.columns([1, 1.2])
    with left:
        st.subheader("1) Tentukan data baru (belum berlabel)")
        new_x = st.slider("Nilai Fitur 1 (x) — mis. Umur", 10.0, 90.0, 48.0, 1.0)
        new_y = st.slider("Nilai Fitur 2 (y) — mis. Skor Kredit", 10.0, 95.0, 52.0, 1.0)
        k_val = st.slider("Nilai K (jumlah tetangga)", 1, 15, 5, 1)

        new_point = np.array([new_x, new_y])
        pred, votes, neighbors, all_dists = knn_predict(X, y, new_point, k_val)

        st.subheader("2) Hasil Voting")
        vcol1, vcol2 = st.columns(2)
        vcol1.metric("Suara Disetujui", votes["Disetujui"])
        vcol2.metric("Suara Ditolak", votes["Ditolak"])

        if pred == "Disetujui":
            st.success(f"### Keputusan: DISERTUJUI\nMayoritas dari {k_val} tetangga terdekat memilih **Disetujui**.")
        else:
            st.error(f"### Keputusan: DITOLAK\nMayoritas dari {k_val} tetangga terdekat memilih **Ditolak**.")

        st.markdown("**3) Tetangga terdekat yang terpilih (diurutkan dari jarak terkecil):**")
        neigh_rows = []
        for rank, (i, d, lbl, nx, ny) in enumerate(neighbors, start=1):
            neigh_rows.append({
                "Peringkat": rank,
                "Koordinat (x,y)": f"({nx:.1f}, {ny:.1f})",
                "Jarak": f"{d:.3f}",
                "Label": lbl,
            })
        st.dataframe(neigh_rows, use_container_width=True, hide_index=True)

    with right:
        st.subheader("Peta data & tetangga terdekat")
        fig3, ax3 = plt.subplots(figsize=(7, 6))
        for label in LABELS:
            mask = y == label
            ax3.scatter(X[mask, 0], X[mask, 1], c=COLORS[label], marker=MARKERS[label],
                        s=70, edgecolor="white", linewidth=0.6, label=f"Data lama: {label}", alpha=0.85)

        # neighbor lines + highlight
        for i, d, lbl, nx, ny in neighbors:
            ax3.plot([new_x, nx], [new_y, ny], color="#7f8c8d", alpha=0.35, linewidth=1)
            ax3.scatter([nx], [ny], facecolors="none", edgecolors="#f39c12", s=200, linewidths=2.2, zorder=4)

        # radius circle
        radius = neighbors[-1][1]
        circle = Circle((new_x, new_y), radius, color="#3498db", fill=False,
                            linestyle="--", linewidth=1.8, alpha=0.8, label=f"Radius ke tetangga ke-{k_val}")
        ax3.add_patch(circle)

        # new point
        ax3.scatter([new_x], [new_y], c=COLORS[pred], marker="*", s=320,
                    edgecolor="black", linewidth=1.2, zorder=7, label=f"Data baru → {pred}")
        ax3.annotate("Data baru", (new_x, new_y), textcoords="offset points", xytext=(8, 8), fontsize=9, weight="bold")

        ax3.set_xlabel("Fitur 1 (x) — mis. Umur")
        ax3.set_ylabel("Fitur 2 (y) — mis. Skor Kredit")
        ax3.set_title(f"Simulasi K-NN (K={k_val}) — Mekanisme: jarak → pilih K terdekat → voting")
        ax3.legend(loc="lower right", fontsize=8)
        ax3.grid(True, alpha=0.3)
        ax3.set_xlim(10, 85)
        ax3.set_ylim(10, 95)
        st.pyplot(fig3)
        plt.close(fig3)

        st.caption(
            "Lingkaran biru putus-putus menunjukkan batas jarak sampai tetangga ke-K. "
            "Titik yang dilingkari kuning adalah K tetangga terdekat yang ikut voting."
        )

    with st.expander("Lihat semua jarak ke seluruh data (bukti 'lazy': semua data diperiksa)"):
        all_rows = []
        for i, d, lbl, nx, ny in all_dists:
            all_rows.append({
                "Koordinat (x,y)": f"({nx:.1f}, {ny:.1f})",
                "Jarak ke data baru": f"{d:.3f}",
                "Label": lbl,
                "Termasuk K terdekat?": "✅ Ya" if any(n[0] == i for n in neighbors) else "—",
            })
        st.dataframe(all_rows, use_container_width=True, hide_index=True)
        st.caption(
            f"Total {len(all_dists)} data diperiksa. Inilah sifat lazy learner: "
            "tidak ada model yang dipakai untuk memangkas pencarian — semua jarak dihitung saat prediksi."
        )

# ========== TAB 5: RINGKASAN ==========
with tab5:
    st.header("Ringkasan Mekanisme K-NN")
    st.markdown(
        r"""
### Tiga poin utama (sesuai tugas)

1. **Mekanisme Lazy Learning**
   - K-NN *tidak membangun model* saat pelatihan. Data hanya disimpan.
   - Perhitungan baru dilakukan saat ada data yang akan diprediksi → makanya disebut *lazy* (santai/menunda).
   - Dampak: pelatihan instan, tapi prediksi bisa lambat & boros memori pada data besar.

2. **Pengukuran Jarak Koordinat**
   - Kemiripan ditentukan oleh **jarak** di ruang fitur (umumnya Euclidean): $d=\sqrt{\sum (x_i-y_i)^2}$.
   - Data dengan jarak terkecil dianggap paling "mirip" (tetangga terdekat).
   - Karena berbasis jarak, K-NN **sensitif terhadap skala fitur** → perlu normalisasi.

3. **Peran Nilai K dalam Penetapan Keputusan**
   - $K$ menentukan berapa banyak tetangga terdekat yang ikut **voting**.
   - K kecil → sensitif terhadap noise/pencilan (batas keputusan rumit).
   - K besar → lebih halus tapi bisa mengabaikan pola lokal.
   - Keputusan akhir = kelas dengan suara terbanyak di antara $K$ tetangga.
"""
    )

    st.subheader("Kelebihan & Kekurangan (dari materi)")
    k1, k2 = st.columns(2)
    with k1:
        st.markdown("**✅ Kelebihan**")
        st.markdown(
            """
- **Sangat fleksibel:** mampu mengikuti pola sebaran data yang berliku-liku tanpa perlu asumsi bentuk di awal.
- **Pelatihan instan:** memasukkan data baru ke sistem tidak memerlukan proses latihan ulang dari nol.
"""
        )
    with k2:
        st.markdown("**⚠️ Kekurangan**")
        st.markdown(
            """
- **Lambat dan rakus memori:** setiap prediksi harus menghitung jarak ke seluruh data historis.
- **Buta skala data:** variabel berskala besar (mis. gaji jutaan) dapat mendominasi jarak jika tidak dinormalisasi.
- **Rentan pencilan (terutama saat K kecil):** satu tetangga noise bisa mengubah keputusan.
"""
        )

    st.subheader("Komparasi Singkat (Konteks Materi)")
    st.markdown(
        """
| Aspek | K-NN (Tetangga Terdekat) |
|---|---|
| Bentuk keputusan | Wilayah fleksibel mengikuti sebaran titik |
| Transparansi | Rendah: alasan keputusan bersandar pada kemiripan tetangga |
| Pengaruh skala fitur | Sangat fatal jika tidak dinormalisasi |
| Ketahanan pencilan | Rentan, terutama jika $K$ kecil ($K=1$) |
| Beban komputasi saat prediksi | Berat (memindai seluruh basis data tiap kali menebak) |
"""
    )

    st.caption("Sumber materi: P5 AI - 3 Jenis Algoritma.pdf, Bagian 2.B (Algoritma Berbasis Jarak / K-Nearest Neighbors).")
