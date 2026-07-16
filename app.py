import joblib
import pandas as pd
import streamlit as st
from pathlib import Path

MODEL_PATH = Path(__file__).parent / "best_model.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

def build_features(product_name, ram_gb, rom_gb, processor, display_resolution,
                   order_month, order_dayofweek, is_weekend):
    processor_brand = "Intel" if processor.startswith("i") else "AMD"
    digits = "".join(ch for ch in processor if ch.isdigit())
    processor_tier = int(digits) if digits else 0
    spec_score = (ram_gb / 8) + (rom_gb / 512) + processor_tier

    return pd.DataFrame([{
        "product_name": product_name,
        "processor_brand": processor_brand,
        "display_resolution": display_resolution.upper(),
        "ram_gb": float(ram_gb),
        "rom_gb": float(rom_gb),
        "processor_tier": processor_tier,
        "order_month": order_month,
        "order_dayofweek": order_dayofweek,
        "is_weekend": int(is_weekend),
        "spec_score": spec_score,
    }])

def main():
    st.set_page_config(page_title="Laptop Price Predictor", page_icon="💻", layout="centered")
    st.title("💻 Laptop Price Predictor")
    st.caption("Powered by AdaBoost model (R² ≈ 0.75)")

    if not MODEL_PATH.exists():
        st.error("best_model.pkl not found. Run the notebook save cell first.")
        st.stop()

    model = load_model()

    with st.form("predict_form"):
        col1, col2 = st.columns(2)

        with col1:
            brand = st.selectbox(
                "Brand",
                ["Hp Laptop", "Asus Laptop", "Lenovo Laptop", "Dell Laptop"],
            )
            processor = st.selectbox(
                "Processor",
                ["i3", "i5", "i7", "i9", "Ryzen 3", "Ryzen 5", "Ryzen 7", "Ryzen 9"],
            )
            ram_gb = st.selectbox("RAM (GB)", [8, 16, 32])
            display = st.selectbox("Display", ["FHD", "4K"])

        with col2:
            rom_gb = st.selectbox("Storage (GB)", [512, 1024, 2048])
            order_month = st.slider("Order month", 1, 12, 7)
            order_day = st.selectbox(
                "Day of week",
                ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
            )
            is_weekend = st.checkbox("Weekend order")

        submitted = st.form_submit_button("Predict Price", type="primary")

    if submitted:
        day_map = {
            "Monday": 0, "Tuesday": 1, "Wednesday": 2, "Thursday": 3,
            "Friday": 4, "Saturday": 5, "Sunday": 6,
        }

        features = build_features(
            product_name=brand,
            ram_gb=ram_gb,
            rom_gb=rom_gb,
            processor=processor,
            display_resolution=display,
            order_month=order_month,
            order_dayofweek=day_map[order_day],
            is_weekend=is_weekend,
        )

        price = model.predict(features)[0]
        st.success(f"**Predicted price: ₹{price:,.0f}**")

        with st.expander("Feature details"):
            st.dataframe(features, use_container_width=True)

if __name__ == "__main__":
    main()