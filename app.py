# app.py
import streamlit as st
import pandas as pd
import numpy as np
import sqlite3
import os
import joblib
from datetime import datetime
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# -----------------------
# Konfigurasi file dan nama
# -----------------------
CSV_PATH = "df_final_jawa.csv"
MODEL_PATH = "model_linear_regression.pkl"
DB_PATH = "data_daerah.db"
TABLE_NAME = "daerah"
TARGET_COL = "Skor Ketenangan"

# -----------------------
# Fungsi utilitas
# -----------------------
@st.cache_data(show_spinner=False)
def load_csv(path=CSV_PATH):
    df = pd.read_csv(path)
    return df

def get_safe_columns(df, target_col=TARGET_COL):
    non_num_cols = df.select_dtypes(exclude=['int64', 'float64', 'float']).columns.tolist()
    if target_col not in df.columns:
        st.warning(f"Kolom target '{target_col}' tidak ditemukan di CSV.")
    columns = df.columns.tolist()
    safe_columns = [col.replace(" ", "_").replace("(", "").replace(")", "") for col in columns]
    return dict(zip(columns, safe_columns))

def init_db(conn, df):
    cur = conn.cursor()
    col_map = get_safe_columns(df)
    safe_columns = list(col_map.values())
    df_safe = df.copy()
    df_safe.columns = safe_columns

    col_defs = []
    for col in safe_columns:
        if df_safe[col].dtype in ['float64', 'int64']:
            col_defs.append(f'"{col}" REAL')
        else:
            col_defs.append(f'"{col}" TEXT')
    col_defs_str = ", ".join(col_defs)

    cur.execute(f"""
    CREATE TABLE IF NOT EXISTS {TABLE_NAME} (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        {col_defs_str}
    );
    """)
    conn.commit()

    cur.execute(f"SELECT COUNT(*) FROM {TABLE_NAME};")
    if cur.fetchone()[0] == 0:
        df_safe.to_sql(TABLE_NAME, conn, if_exists="append", index=False)
    conn.commit()

def insert_daerah(conn, nama_daerah, features_dict, skor_pred):
    cur = conn.cursor()
    safe_data = {}
    for k, v in features_dict.items():
        safe_key = k.replace(" ", "_").replace("(", "").replace(")", "")
        safe_data[safe_key] = v
    safe_data[TARGET_COL.replace(" ", "_")] = float(skor_pred)
    safe_data["Kabupaten/Kota"] = nama_daerah
    cols = ", ".join([f'"{col}"' for col in safe_data.keys()])
    placeholders = ", ".join(["?" for _ in safe_data])
    values = list(safe_data.values())
    cur.execute(f"INSERT INTO {TABLE_NAME} ({cols}) VALUES ({placeholders})", values)
    conn.commit()

def fetch_all(conn):
    return pd.read_sql_query(f"SELECT * FROM {TABLE_NAME}", conn)

def delete_row(conn, row_id):
    cur = conn.cursor()
    cur.execute(f"DELETE FROM {TABLE_NAME} WHERE id = ?", (int(row_id),))
    conn.commit()

def update_row(conn, row_id, data_dict):
    cur = conn.cursor()
    safe_data = {}
    for k, v in data_dict.items():
        safe_key = k.replace(" ", "_").replace("(", "").replace(")", "")
        safe_data[safe_key] = v
    set_clause = ", ".join([f'"{k}" = ?' for k in safe_data.keys()])
    values = list(safe_data.values()) + [int(row_id)]
    cur.execute(f"UPDATE {TABLE_NAME} SET {set_clause} WHERE id = ?", values)
    conn.commit()

# -----------------------
# Fungsi model
# -----------------------
def train_and_save_model(df, target_col=TARGET_COL, model_path=MODEL_PATH):
    num_cols = df.select_dtypes(include=['int64', 'float64', 'float']).columns.tolist()
    if target_col in num_cols:
        num_cols.remove(target_col)
    X = df[num_cols]
    y = df[target_col]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    pipeline = Pipeline([('scaler', StandardScaler()), ('lr', LinearRegression())])
    pipeline.fit(X_train, y_train)
    joblib.dump(pipeline, model_path)
    return pipeline

def load_or_train_model(df):
    if os.path.exists(MODEL_PATH):
        try:
            return joblib.load(MODEL_PATH)
        except Exception:
            return train_and_save_model(df)
    else:
        return train_and_save_model(df)

# -----------------------
# Styling (TAMBAHAN TAMPILAN)
# -----------------------
st.set_page_config(page_title="Sistem Rekomendasi Daerah Tenang", layout="wide")
# Custom CSS untuk mempercantik tampilan
st.markdown(
    """
    <style>
    /* Background gradient untuk app */
    .stApp {
        background: linear-gradient(180deg, #f6f9ff 0%, #eef7f3 100%);
    }
    /* Card-like sections */
    .card {
        background: rgba(255, 255, 255, 0.85);
        border-radius: 14px;
        padding: 18px;
        box-shadow: 0 6px 18px rgba(20, 40, 80, 0.08);
        border: 1px solid rgba(120,120,140,0.06);
    }
    .card h3 {
        margin: 0 0 8px 0;
    }
    .big-title {
        font-size: 28px;
        font-weight: 700;
    }
    /* Style untuk tombol download / simpan */
    div.stButton > button {
        background: linear-gradient(90deg,#6EE7B7,#3B82F6);
        color: white;
        border: none;
        padding: 8px 14px;
        font-weight: 600;
        border-radius: 10px;
        box-shadow: none;
    }
    /* Style untuk danger button (hapus) */
    .danger-btn button {
        background: linear-gradient(90deg,#ff7a7a,#ff4d4d) !important;
    }
    /* Rounded input boxes and labels */
    .stTextInput>div>div>input, .stNumberInput>div>div>input{
        border-radius: 8px;
        padding: 8px;
    }
    /* Make captions subtle */
    .stCaption { color: #475569; font-size: 13px; }
    /* Responsive tweaks */
    @media (max-width: 600px) {
        .big-title { font-size: 20px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Header area with title + subtitle in a card
st.markdown(
    """
    <div class="card" style="display:flex; align-items:center; justify-content:space-between; gap:20px;">
        <div>
            <div class="big-title">🌿 Sistem Rekomendasi Daerah yang Tenang dan Nyaman</div>
            <div style="color:#374151; margin-top:6px;">Analisis dan rekomendasi berdasarkan data demografi & wilayah yang didapat dari BPS</div>
        </div>
        
    </div>
    """.format(csv_name=os.path.basename(CSV_PATH)),
    unsafe_allow_html=True
)

# -----------------------
# Validasi file CSV
# -----------------------
if not os.path.exists(CSV_PATH):
    st.error(f"File CSV tidak ditemukan: {CSV_PATH}")
    st.stop()

# -----------------------
# Load data & model & DB
# -----------------------
df_csv = load_csv(CSV_PATH)
numeric_features = df_csv.select_dtypes(include=['int64', 'float64']).columns.tolist()
if TARGET_COL in numeric_features:
    numeric_features.remove(TARGET_COL)

model = load_or_train_model(df_csv)
conn = sqlite3.connect(DB_PATH, check_same_thread=False)
init_db(conn, df_csv)
df_db = fetch_all(conn)

# -----------------------
# Sidebar: filter & info (rapi)
# -----------------------
with st.sidebar:
    st.markdown("""
<div class='card' style='background-color: #F4FFF4; padding: 15px; border-radius: 8px; box-shadow: 2px 2px 5px rgba(0,0,0,0.1);'>
    <h3 style='color: #2e8b57; margin-top: 0;'>🔎 Filter Data</h3>
    <p style='margin-bottom: 0;'>Gunakan filter untuk mempersempit daftar daerah.</p>
</div>
""", unsafe_allow_html=True)
    st.markdown("---")
    # Provinsi filter
    prov_options = ["Semua"]
    if "Provinsi" in df_db.columns:
        prov_options += sorted(df_db["Provinsi"].dropna().unique().tolist())
    prov_filter = st.selectbox("Filter Provinsi:", prov_options)

    # Slider untuk batas minimum beberapa kolom (taruh di sidebar agar rapi)
    skor_min = st.slider("Skor Ketenangan > ", 0, 100, 0)
    # Use safe check for columns existence (database kolom sudah menggunakan underscore)
    max_penduduk = int(df_db["Jumlah_Penduduk_Ribu"].max()) if "Jumlah_Penduduk_Ribu" in df_db.columns else 0
    penduduk_min = st.slider("Jumlah Penduduk (ribu) >", 0, max(1, max_penduduk), 0)

    max_luas = int(df_db["Luas_Wilayah_Km2"].max()) if "Luas_Wilayah_Km2" in df_db.columns else 0
    luas_min = st.slider("Luas Wilayah (km²) >", 0, max(1, max_luas), 0)

    max_jarak = int(df_db["Jarak_Ke_Ibukota_Km"].max()) if "Jarak_Ke_Ibukota_Km" in df_db.columns else 0
    jarak_min = st.slider("Jarak ke Ibukota (km) >", 0, max(1, max_jarak), 0)

    st.markdown("---")
    st.markdown("""
<div class='card' style='background-color: #EEEFFEFF; padding: 15px; border-radius: 8px; box-shadow: 2px 2px 5px rgba(0,0,0,0.1);'>
    <h3 style='color: #5D99FBFF; margin-top: 0;'>ℹ️ Statistik Cepat</h3>    
</div>
""", unsafe_allow_html=True)    
    st.markdown("---")
    total_rows = len(df_db)
    avg_score = df_db[TARGET_COL.replace(" ", "_")].mean() if TARGET_COL.replace(" ", "_") in df_db.columns else np.nan
    st.metric("Total Daerah", total_rows)
    st.metric("Rata-rata Skor", f"{avg_score:.2f}" if not np.isnan(avg_score) else "N/A")
    st.markdown("</div>", unsafe_allow_html=True)

# -----------------------
# Filter data sesuai pilihan sidebar
# -----------------------
filtered_df = df_db.copy()

# Filter skor ketenangan
if TARGET_COL.replace(' ', '_') in df_db.columns:
    filtered_df = filtered_df[filtered_df[TARGET_COL.replace(' ', '_')] > skor_min]

# Filter provinsi
if prov_filter != "Semua" and "Provinsi" in df_db.columns:
    filtered_df = filtered_df[filtered_df["Provinsi"] == prov_filter]

# Filter tambahan
if "Jumlah_Penduduk_Ribu" in filtered_df.columns:
    filtered_df = filtered_df[filtered_df["Jumlah_Penduduk_Ribu"] > penduduk_min]

if "Luas_Wilayah_Km2" in filtered_df.columns:
    filtered_df = filtered_df[filtered_df["Luas_Wilayah_Km2"] > luas_min]

if "Jarak_Ke_Ibukota_Km" in filtered_df.columns:
    filtered_df = filtered_df[filtered_df["Jarak_Ke_Ibukota_Km"] >= jarak_min]

filtered_df = filtered_df.reset_index(drop=True)

# -----------------------
# Konten utama: metrics + tabel editable + aksi
# -----------------------
st.markdown("<div class='card' style='margin-top:16px;'>", unsafe_allow_html=True)
st.subheader("📋 Data Daerah dengan Faktor dan Skor Ketenangan")


# Ringkasan cepat (3 metrics) — tampilkan di atas tabel
col1, col2, col3 = st.columns([1,1,1])
with col1:
    st.metric("Daerah Tampil", len(filtered_df))
with col2:
    if "Jumlah_Penduduk_Ribu" in filtered_df.columns:
        st.metric("Max Penduduk (ribu)", int(filtered_df["Jumlah_Penduduk_Ribu"].max()))
    else:
        st.write("")
with col3:
    if TARGET_COL.replace(" ", "_") in filtered_df.columns:
        best = filtered_df.sort_values(TARGET_COL.replace(" ", "_"), ascending=False).head(1)
        if not best.empty:
            st.metric("Tertinggi: Skor", f"{best.iloc[0][TARGET_COL.replace(' ', '_')]:.2f}", best.iloc[0].get("Kabupaten/Kota", "—"))
        else:
            st.write("")

# Tampilkan dengan data_editor di dalam card
edited_df = st.data_editor(
    filtered_df,
    num_rows="dynamic",
    use_container_width=True,
    key="data_editor"
)

# Tombol simpan perubahan ke DB (ditempatkan di baris yang mencolok)
if st.button("💾 Simpan Perubahan ke Database"):
    for i in range(len(edited_df)):
        row_id = int(edited_df.iloc[i]["id"])
        data_dict = edited_df.iloc[i].drop("id").to_dict()
        update_row(conn, row_id, data_dict)
    st.success("Perubahan berhasil disimpan ke database!")
# Tombol export CSV
csv = edited_df.to_csv(index=False).encode("utf-8")
st.download_button("📤 Download CSV dari Data DB", csv, "data_daerah_db.csv", "text/csv")
st.markdown("---")

# Tombol hapus (pakai class danger)
st.subheader("🗑️ Hapus Data Daerah")
delete_ids = st.multiselect("Pilih ID untuk dihapus:", edited_df["id"].tolist())
if st.button("🗑️ Hapus Baris yang Dipilih", key="delete_btn"):
    for rid in delete_ids:
        delete_row(conn, rid)
    st.success(f"{len(delete_ids)} baris berhasil dihapus.")
    st.rerun()
st.markdown("---")


# -----------------------
# Form prediksi baru (disusun rapi dalam card terpisah)
# -----------------------

st.subheader("🧮 Prediksi Skor untuk Daerah Baru")
st.caption("Isi nilai numerik (default = median data) lalu tekan tombol '📈 Prediksi & Simpan'.")

with st.form("prediksi"):
    col_a, col_b = st.columns([2,1])
    with col_a:
        nama_daerah = st.text_input("Nama Daerah (Kabupaten/Kota)")
        provinsi = st.text_input("Provinsi")
    with col_b:
        st.write(" ")
        # tampilkan preview timestamp
        st.markdown(f"**{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}**")
    input_vals = {}
    # tampilkan fitur numerik secara kolom dua per baris agar ringkas
    if len(numeric_features) == 0:
        st.info("Tidak ada fitur numerik di CSV untuk prediksi.")
    else:
        # buat grid dua kolom untuk input fitur
        cols = st.columns(2)
        for i, feat in enumerate(numeric_features):
            val = float(df_csv[feat].median())
            with cols[i % 2]:
                input_vals[feat] = st.number_input(feat, value=val, format="%.3f")
    submit = st.form_submit_button("📈 Prediksi & Simpan")
    if submit:
        if not nama_daerah or not provinsi:
            st.error("Nama Daerah dan Provinsi wajib diisi!")
        else:
            X_new = np.array([[input_vals[feat] for feat in numeric_features]])
            skor_pred = float(model.predict(X_new)[0])
            st.success(f"Skor Ketenangan: **{skor_pred:.2f}**")
            features_dict = {**input_vals, "Provinsi": provinsi}
            insert_daerah(conn, nama_daerah, features_dict, skor_pred)
            st.rerun()
            
st.markdown("</div>", unsafe_allow_html=True)

# -----------------------
# Footer sederhana
# -----------------------
st.markdown(
    """
    <div style="margin-top:18px; text-align:center; color:#6b7280; font-size:13px;">
        Dibuat untuk: Sistem Rekomendasi Daerah Tenang dan Nyaman • © 2025 • Oleh Tim Magang
    </div>
    """,
    unsafe_allow_html=True
)
