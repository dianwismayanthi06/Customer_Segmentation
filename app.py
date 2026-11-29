import streamlit as st
import pandas as pd
import plotly.express as px

# 1. Konfigurasi Halaman
st.set_page_config(
    page_title="Telco Customer Segmentation Dashboard",
    page_icon="📊",
    layout="wide"
)

# 2. Load Data dengan Caching agar Cepat
@st.cache_data
def load_data():
    df = pd.read_csv("telco_clustered.csv")
    comp = pd.read_csv("model_comparison.csv")
    
    persona_map = {
        0: "Cluster 0: Pelanggan Reguler (Non-Internet)",
        1: "Cluster 1: Pelanggan Baru Rentan Churn",
        2: "Cluster 2: Pelanggan Loyal Jangka Panjang"
    }
    df["Segment"] = df["Cluster"].map(persona_map)
    return df, comp

df, df_comp = load_data()

# Palet warna konsisten untuk setiap segmen
COLOR_MAP = {
    "Cluster 0: Pelanggan Reguler (Non-Internet)": "#4682B4",     # SteelBlue
    "Cluster 1: Pelanggan Baru Rentan Churn": "#DC143C",   # Crimson (High Risk)
    "Cluster 2: Pelanggan Loyal Jangka Panjang": "#6A5ACD"       # SlateBlue/Purple (VIP)
}

# 3. Sidebar Filter
st.sidebar.header("🎛️ Filter Segmen & Pelanggan")

selected_segments = st.sidebar.multiselect(
    "Pilih Segmen Pelanggan:",
    options=sorted(df["Segment"].unique()),
    default=sorted(df["Segment"].unique())
)

selected_contracts = st.sidebar.multiselect(
    "Jenis Kontrak:",
    options=df["Contract"].unique(),
    default=df["Contract"].unique()
)

churn_filter = st.sidebar.radio(
    "Status Churn:",
    options=["Semua", "Yes (Churn)", "No (Bertahan)"],
    index=0
)

# Terapkan Filter
df_filtered = df[
    (df["Segment"].isin(selected_segments)) &
    (df["Contract"].isin(selected_contracts))
]

if churn_filter == "Yes (Churn)":
    df_filtered = df_filtered[df_filtered["Churn"] == "Yes"]
elif churn_filter == "No (Bertahan)":
    df_filtered = df_filtered[df_filtered["Churn"] == "No"]

# 4. Header & KPI Cards
st.title("📊 Telco Customer Segmentation Dashboard")
st.markdown(
    "Segmentasi pelanggan menggunakan algoritma **K-Prototypes ($K = 3$)** pada data campuran "
    "variabel numerik dan kategorik untuk mengidentifikasi risiko *churn* dan strategi retensi."
)

if df_filtered.empty:
    st.warning("Tidak ada data yang sesuai dengan kombinasi filter yang dipilih. Silakan ubah filter di sidebar.")
    st.stop()

col1, col2, col3, col4 = st.columns(4)
total_cust = len(df_filtered)
avg_tenure = df_filtered["tenure"].mean()
avg_monthly = df_filtered["MonthlyCharges"].mean()
churn_rate = (df_filtered["Churn"] == "Yes").mean() * 100

col1.metric("Total Pelanggan", f"{total_cust:,}")
col2.metric("Rata-rata Tenure", f"{avg_tenure:.1f} Bulan")
col3.metric("Rata-rata Tagihan/Bulan", f"${avg_monthly:.2f}")
col4.metric("Churn Rate", f"{churn_rate:.1f}%")

st.divider()

# 5. Navigasi Tab Utama
tab1, tab2, tab3, tab4 = st.tabs([
    "🎯 Profil Segmen & Strategi Bisnis",
    "📈 Distribusi Variabel Numerik & Kategorik",
    "🧪 Evaluasi Model K-Based Clustering",
    "📋 Data Pelanggan"
])

# --- TAB 1: PROFIL SEGMEN & STRATEGI ---
with tab1:
    c1, c2 = st.columns(2)
    
    # Ringkasan agregat per segmen
    seg_summary = df_filtered.groupby("Segment", as_index=False).agg(
        Jumlah_Pelanggan=("Churn", "count"),
        Churn_Rate=("Churn", lambda x: round((x == "Yes").mean() * 100, 1)),
        Avg_Tenure=("tenure", "mean"),
        Avg_Monthly=("MonthlyCharges", "mean"),
        Avg_Total=("TotalCharges", "mean")
    )
    
    with c1:
        fig_pop = px.bar(
            seg_summary,
            x="Segment",
            y="Jumlah_Pelanggan",
            color="Segment",
            text="Jumlah_Pelanggan",
            color_discrete_map=COLOR_MAP,
            title="Distribusi Jumlah Pelanggan per Segmen"
        )
        fig_pop.update_layout(showlegend=False, xaxis_title="", yaxis_title="Jumlah Pelanggan")
        st.plotly_chart(fig_pop, use_container_width=True)
        
    with c2:
        fig_churn = px.bar(
            seg_summary,
            x="Segment",
            y="Churn_Rate",
            color="Segment",
            text=seg_summary["Churn_Rate"].astype(str) + "%",
            color_discrete_map=COLOR_MAP,
            title="Tingkat Churn Rate (%) per Segmen"
        )
        fig_churn.update_layout(showlegend=False, xaxis_title="", yaxis_title="Churn Rate (%)")
        st.plotly_chart(fig_churn, use_container_width=True)

    st.subheader("💡 Persona Segmen & Rekomendasi Tindakan Bisnis")
    p1, p2, p3 = st.columns(3)
    
    with p1:
        st.info(
            "**Cluster 0: Pelanggan Reguler (Non-Internet)**\n\n"
            "- **Profil:** Tenure ~29 bln, tagihan rendah ($25.6/bln), tanpa layanan internet, bayar via *Mailed check*.\n"
            "- **Risiko Churn:** Rendah (11.2%).\n"
            "- **Strategi:** *Cross-selling* paket internet entry-level (DSL) dengan harga promo ringan dan edukasi peralihan ke tagihan digital."
        )
    with p2:
        st.error(
            "**Cluster 1: Pelanggan Baru Rentan Churn**\n\n"
            "- **Profil:** Pelanggan baru (~15 bln), pengguna *Fiber optic* bertarif tinggi ($74.4/bln), kontrak bulanan, tanpa *TechSupport*.\n"
            "- **Risiko Churn:** **Sangat Tinggi (46.3%)** — prioritas utama retensi.\n"
            "- **Strategi:** Tawarkan diskon peralihan ke kontrak 1 tahun, bundling gratis *TechSupport* 3 bulan pertama, dan insentif *auto-pay*."
        )
    with p3:
        st.success(
            "**Cluster 2: Pelanggan Loyal Jangka Panjang**\n\n"
            "- **Profil:** Pelanggan lama (~60 bln), tagihan & CLV tertinggi ($89.6/bln; total >$5.300), kontrak 2 tahun, auto-transfer & aktif *TechSupport*.\n"
            "- **Risiko Churn:** Rendah (14.3%).\n"
            "- **Strategi:** Pertahankan dengan program loyalitas VIP, prioritas layanan teknis, dan penawaran *upgrade* perangkat/kecepatan."
        )

# --- TAB 2: DISTRIBUSI VARIABEL ---
with tab2:
    st.subheader("Perbandingan Variabel Numerik Antar Segmen")
    num_choice = st.selectbox(
        "Pilih Variabel Numerik:",
        options=["tenure", "MonthlyCharges", "TotalCharges"],
        format_func=lambda x: {
            "tenure": "Tenure (Lama Berlangganan - Bulan)",
            "MonthlyCharges": "Monthly Charges (Tagihan Bulanan - $)",
            "TotalCharges": "Total Charges (Total Akumulasi Tagihan - $)"
        }[x]
    )
    
    fig_box = px.box(
        df_filtered,
        x="Segment",
        y=num_choice,
        color="Segment",
        color_discrete_map=COLOR_MAP,
        title=f"Sebaran {num_choice} Berdasarkan Segmen"
    )
    fig_box.update_layout(showlegend=False, xaxis_title="")
    st.plotly_chart(fig_box, use_container_width=True)
    
    st.subheader("Komposisi Variabel Kategorik Antar Segmen")
    cat_choice = st.selectbox(
        "Pilih Variabel Kategorik:",
        options=["Contract", "InternetService", "PaymentMethod", "TechSupport", "PaperlessBilling", "Dependents"]
    )
    
    cat_prop = (
        df_filtered.groupby(["Segment", cat_choice])
        .size()
        .reset_index(name="Count")
    )
    fig_cat = px.bar(
        cat_prop,
        x="Segment",
        y="Count",
        color=cat_choice,
        barmode="stack",
        text_auto=True,
        title=f"Proporsi {cat_choice} di Setiap Segmen"
    )
    fig_cat.update_layout(xaxis_title="", yaxis_title="Jumlah Pelanggan")
    st.plotly_chart(fig_cat, use_container_width=True)

# --- TAB 3: EVALUASI MODEL ---
with tab3:
    st.subheader("Perbandingan Metode K-Based Clustering pada Data Campuran")
    st.markdown(
        "Dataset Telco Customer Churn terdiri dari kombinasi **3 variabel numerik** (`tenure`, `MonthlyCharges`, `TotalCharges`) "
        "dan **6 variabel kategorik**. Sesuai tipe data pada metode *k-based clustering*:\n"
        "- **K-Means** hanya sesuai untuk data numerik, sedangkan **K-Modes** hanya memproses data kategorik.\n"
        "- Untuk data campuran, metode utama yang digunakan adalah **K-Prototypes**, dibandingkan dengan alternatif **K-Medoids berbasis matriks jarak Gower**."
    )
    
    st.dataframe(df_comp, use_container_width=True, hide_index=True)
    
    st.info(
        "**Kesimpulan Pemilihan Model:** **K-Prototypes ($K=3$)** menghasilkan *Gower Silhouette Score* lebih tinggi (**0.2652**) "
        "dibandingkan K-Medoids + Gower (**0.2319**), serta memberikan pemisahan segmen bisnis dan tingkat *churn* yang sangat kontras."
    )

# --- TAB 4: DATA EXPLORER ---
with tab4:
    st.subheader("Tabel Data Pelanggan Hasil Clustering")
    st.dataframe(df_filtered, use_container_width=True)
    
    csv_download = df_filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Unduh Data Terfilter (CSV)",
        data=csv_download,
        file_name="telco_segmented_filtered.csv",
        mime="text/csv"
    )
