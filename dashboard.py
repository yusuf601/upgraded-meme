import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# Konfigurasi halaman
st.set_page_config(
    page_title="Diamond Price Prediction Dashboard", 
    layout="wide", 
    page_icon="💎"
)

DATA_DIR = Path("metrics")

@st.cache_data
def load_data(filename: str) -> pd.DataFrame:
    """Load CSV data from the metrics directory with caching."""
    path = DATA_DIR / filename
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()

# Load semua dataset yang tersedia di direktori metrics
sample_diamonds = load_data("sample_diamonds.csv")
eda_summary = load_data("eda_summary.csv")
model_comparison = load_data("model_comparison.csv")
rf_feature_importance = load_data("rf_feature_importance.csv")
model_predictions = load_data("model_predictions.csv")
demo_predictions = load_data("demo_predictions.csv")

def render_overview():
    """Halaman Beranda dashboard."""
    st.title("💎 Diamond Price Prediction Dashboard")
    st.markdown("""
    Selamat datang di **Diamond Price Prediction Dashboard**!
    Dashboard ini menyediakan ringkasan analisis data eksploratif (EDA), evaluasi performa berbagai model machine learning, 
    serta visualisasi hasil prediksi harga berlian berdasarkan atribut-atribut seperti karat, kualitas potongan (cut), dan lainnya.
    """)
    if not sample_diamonds.empty:
        st.subheader("Sekilas Data Sampel Berlian")
        
        # Metrik utama
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Data Sampel", f"{len(sample_diamonds):,}")
        col2.metric("Rata-rata Harga", f"${sample_diamonds['price'].mean():,.2f}")
        col3.metric("Rata-rata Karat", f"{sample_diamonds['carat'].mean():,.2f}")
        
        st.dataframe(sample_diamonds.head(15), use_container_width=True)

def render_eda():
    """Halaman Exploratory Data Analysis."""
    st.title("📊 Exploratory Data Analysis (EDA)")
    
    if not eda_summary.empty:
        st.subheader("Ringkasan Statistik (Numerik)")
        if "Unnamed: 0" in eda_summary.columns:
            eda_summary_display = eda_summary.rename(columns={"Unnamed: 0": "Feature"}).set_index("Feature")
        else:
            eda_summary_display = eda_summary
        st.dataframe(eda_summary_display.style.format("{:.2f}"), use_container_width=True)
    
    if not sample_diamonds.empty:
        st.subheader("Distribusi Harga Berlian")
        fig_price = px.histogram(
            sample_diamonds, x="price", nbins=50, 
            color_discrete_sequence=["#636EFA"]
        )
        st.plotly_chart(fig_price, use_container_width=True)
        
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Harga vs Karat")
            fig_scatter = px.scatter(
                sample_diamonds, x="carat", y="price", color="cut", 
                title="Hubungan Karat dan Harga",
                opacity=0.6
            )
            st.plotly_chart(fig_scatter, use_container_width=True)
        
        with col2:
            st.subheader("Distribusi Harga berdasarkan Cut")
            fig_box = px.box(
                sample_diamonds, x="cut", y="price", color="cut", 
                title="Distribusi Harga Tiap Kualitas Potongan"
            )
            st.plotly_chart(fig_box, use_container_width=True)

def render_model_performance():
    """Halaman evaluasi metrik model."""
    st.title("📈 Evaluasi Performa Model")
    
    if not model_comparison.empty:
        st.subheader("Tabel Perbandingan Model")
        st.markdown("Perbandingan matrik evaluasi seperti RMSE (Root Mean Square Error) dan R-Squared (R2).")
        st.dataframe(
            model_comparison.style.highlight_max(subset=['Test_R2', 'Train_R2'], color='rgba(76, 175, 80, 0.4)')
                                  .highlight_min(subset=['Test_RMSE', 'Train_RMSE'], color='rgba(76, 175, 80, 0.4)'), 
            use_container_width=True
        )
        
        col1, col2 = st.columns(2)
        with col1:
            fig_r2 = px.bar(
                model_comparison, x="Model", y=["Train_R2", "Test_R2"], 
                barmode="group", title="Perbandingan R-Squared (R2)"
            )
            st.plotly_chart(fig_r2, use_container_width=True)
            
        with col2:
            fig_rmse = px.bar(
                model_comparison, x="Model", y=["Train_RMSE", "Test_RMSE"], 
                barmode="group", title="Perbandingan RMSE"
            )
            st.plotly_chart(fig_rmse, use_container_width=True)
            
    if not model_predictions.empty:
        st.subheader("Prediksi vs Harga Aktual pada Data Testing")
        
        model_choices = [c for c in model_predictions.columns if c != "actual" and not c.startswith("Unnamed")]
        if model_choices:
            selected_model = st.selectbox("Pilih Model untuk Divisualisasikan", model_choices)
            
            fig_pred = px.scatter(
                model_predictions, x="actual", y=selected_model, opacity=0.4,
                title=f"Harga Aktual vs Prediksi ({selected_model})",
                labels={"actual": "Harga Aktual", selected_model: "Harga Prediksi"}
            )
            
            # Diagonal ideal line (actual == predicted)
            max_val = max(model_predictions['actual'].max(), model_predictions[selected_model].max())
            fig_pred.add_trace(go.Scatter(
                x=[0, max_val], y=[0, max_val], mode='lines', 
                name='Ideal (Prediksi = Aktual)', 
                line=dict(color='red', dash='dash')
            ))
            st.plotly_chart(fig_pred, use_container_width=True)

def render_feature_importance():
    """Halaman visualisasi Feature Importance."""
    st.title("🎯 Tingkat Kepentingan Fitur (Feature Importance)")
    st.markdown("""
    Visualisasi ini menunjukkan atribut/fitur apa saja yang paling memberikan pengaruh 
    terhadap prediksi harga berlian berdasarkan model Random Forest / XGBoost.
    """)
    
    if not rf_feature_importance.empty:
        # Mengurutkan fitur agar bar terpanjang berada di atas
        df_importance = rf_feature_importance.sort_values("importance", ascending=True)
        fig_importance = px.bar(
            df_importance, 
            x="importance", y="feature", orientation="h", 
            title="Random Forest Feature Importance",
            color="importance", color_continuous_scale="Viridis",
            labels={"importance": "Tingkat Kepentingan", "feature": "Fitur"}
        )
        st.plotly_chart(fig_importance, use_container_width=True)

def render_demo_predictions():
    """Halaman demo prediksi untuk sampel khusus."""
    st.title("🔮 Prediksi Estimasi Harga")
    
    if not demo_predictions.empty:
        st.markdown("Berikut adalah tabel perbandingan hasil prediksi harga dari berbagai model (XGBoost, Random Forest, & KNN) untuk subset sampel uji.")
        st.dataframe(demo_predictions.head(50), use_container_width=True)
        
        st.subheader("Perbandingan Model (10 Sampel Pertama)")
        sample_df = demo_predictions.head(10).reset_index()
        sample_melted = sample_df.melt(
            id_vars=['index', 'carat', 'cut'], 
            value_vars=[c for c in demo_predictions.columns if "price" in c or "pred" in c],
            var_name='Model', value_name='Predicted Price'
        )
        
        fig_demo = px.line(
            sample_melted, x='index', y='Predicted Price', color='Model', markers=True, 
            title="Trend Prediksi antar Model pada Sampel Random",
            hover_data=['carat', 'cut'],
            labels={"index": "ID Sampel", "Predicted Price": "Harga Prediksi ($)"}
        )
        fig_demo.update_xaxes(type='category')
        st.plotly_chart(fig_demo, use_container_width=True)

def main():
    st.sidebar.title("Navigasi")
    st.sidebar.markdown("Silakan pilih menu di bawah untuk melihat berbagai insight dari metrik model:")
    
    pages = {
        "Beranda": render_overview,
        "Analisis Data (EDA)": render_eda,
        "Performa Model": render_model_performance,
        "Feature Importance": render_feature_importance,
        "Demo Prediksi": render_demo_predictions
    }
    
    page = st.sidebar.radio("Halaman", list(pages.keys()))
    
    # Render konten sesuai pilihan sidebar
    pages[page]()
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("Dibuat menggunakan **Streamlit** dan **Plotly** 🚀")

if __name__ == "__main__":
    main()
