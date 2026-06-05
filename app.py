import streamlit as st
import pandas as pd
import joblib
import os
import time

# Page Configuration
st.set_page_config(
    page_title="IoT Vulnerability Detection",
    page_icon="🛡️",
    layout="wide"
)

# Custom CSS for styling
st.markdown("""
    <style>
    .main {
        background-color: #f5f7f9;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #007bff;
        color: white;
    }
    .prediction-card {
        padding: 20px;
        border-radius: 10px;
        background-color: white;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    </style>
    """, unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/shield.png", width=80)
    st.title("Control Panel")
    st.info("Sistem ini menggunakan Machine Learning untuk mendeteksi anomali/serangan pada jaringan IoT.")
    st.markdown("---")
    st.markdown("### Developer Info")
    st.text("ML Team - Mid Semester Project")

# Main Header
st.title("🛡️ IoT Vulnerability Detection System")
st.markdown("Analisis keamanan jaringan IoT secara real-time menggunakan model Random Forest yang dioptimasi.")

# Tabs
tab1, tab2 = st.tabs(["🔍 Prediksi Kerentanan", "📊 Informasi Model"])

with tab1:
    # Load model
    model_path = 'pipeline_terbaik.pkl'

    if os.path.exists(model_path):
        pipeline = joblib.load(model_path)
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.subheader("1. Unggah Data")
            uploaded_file = st.file_uploader("Pilih file CSV", type=["csv"], help="Unggah file trafik jaringan IoT dalam format CSV")
            
            if uploaded_file:
                data = pd.read_csv(uploaded_file)
                st.success(f"Berhasil memuat {len(data)} baris data.")
                
                if st.button("🚀 Jalankan Deteksi"):
                    with st.spinner('Menganalisis pola jaringan...'):
                        time.sleep(1) # Simulate processing
                        predictions = pipeline.predict(data)
                        data['Prediction'] = predictions
                        
                        # Store in session state for persistence
                        st.session_state['results'] = data
                        st.session_state['pred_counts'] = pd.Series(predictions).value_counts()

        with col2:
            st.subheader("2. Hasil Analisis")
            if 'results' in st.session_state and uploaded_file:
                # Metrics
                m1, m2, m3 = st.columns(3)
                total = len(st.session_state['results'])
                attacks = st.session_state['pred_counts'].get(1, 0)
                normal = st.session_state['pred_counts'].get(0, 0)
                
                m1.metric("Total Trafik", total)
                m2.metric("Trafik Normal", normal, delta_color="normal")
                m3.metric("🚨 Ancaman Terdeteksi", attacks, delta=f"{attacks/total*100:.1f}%", delta_color="inverse")
                
                # Table
                with st.expander("Lihat Detail Data Prediksi", expanded=True):
                    # Style the dataframe
                    def color_prediction(val):
                        color = '#ff4b4b' if val == 1 else '#28a745'
                        return f'background-color: {color}; color: white; font-weight: bold'
                    
                    st.dataframe(st.session_state['results'].style.applymap(color_prediction, subset=['Prediction']))
                
                # Download button
                csv = st.session_state['results'].to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 Unduh Hasil Analisis (CSV)",
                    data=csv,
                    file_name='iot_vulnerability_results.csv',
                    mime='text/csv',
                )
            else:
                st.info("Silakan unggah file CSV dan klik tombol 'Jalankan Deteksi' untuk melihat hasil.")
    else:
        st.error(f"❌ Model '{model_path}' tidak ditemukan.")
        st.warning("Pastikan Anda sudah menjalankan training di notebook 'tugas.ipynb' untuk menghasilkan file model.")

with tab2:
    st.subheader("Spesifikasi Model")
    if os.path.exists(model_path):
        st.write("**Tipe Model:** Pipeline (StandardScaler + FeatureSelection + RandomForest)")
        st.write("**Target Label:** 0 (Normal), 1 (Attack/Vulnerable)")
        
        if hasattr(pipeline, 'feature_names_in_'):
            st.write(f"**Jumlah Fitur Input:** {len(pipeline.feature_names_in_)}")
            with st.expander("Lihat Daftar Fitur"):
                st.write(list(pipeline.feature_names_in_))
    else:
        st.info("Informasi model tidak tersedia karena file .pkl belum dibuat.")

# Footer
st.markdown("---")
st.markdown("<center>IoT Security Analysis Tool © 2024</center>", unsafe_allow_html=True)
