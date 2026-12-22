from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
from tensorflow import keras

BASE = Path(__file__).parent

st.set_page_config(page_title="Credit Card Default Predictor", page_icon="💳")


@st.cache_resource
def load_artifacts():
    return (keras.models.load_model(BASE / "ann_model.keras"),
            joblib.load(BASE / "scaler.pkl"),
            joblib.load(BASE / "preprocess.pkl"))


model, scaler, info = load_artifacts()

st.title("💳 Credit Card Default Risk Prediction")
st.write("🔍 Enter the customer details to predict the default risk for next month. "
         "Amounts are in the dataset's currency units.")

row = {}

st.subheader("👤 Customer Details")
row["LIMIT_BAL"] = st.number_input("💰 Credit Limit (LIMIT_BAL)", 0, 2_000_000, 50_000, step=10_000)
row["AGE"] = st.number_input("🎂 Age", 18, 100, 30)
sex = st.selectbox("🧑 Sex", ["F", "M"])
education = st.selectbox("🎓 Education", ["University", "Graduate school", "High School", "Others"])
marriage = st.selectbox("💍 Marital Status", ["Married", "Single", "Other"])

st.subheader("📅 Repayment Status")
st.caption("-1 = paid duly, 1 = 1 month delay, 2 = 2 months delay, and so on "
           "(-2 and 0 also occur in the data)")
months = ["latest month", "2 months ago", "3 months ago",
          "4 months ago", "5 months ago", "6 months ago"]
for col, label in zip(["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"], months):
    row[col] = st.selectbox(f"🕒 {col} ({label})", list(range(-2, 9)), index=2)

st.subheader("🧾 Bill Amounts and Payments")
left, right = st.columns(2)
for i in range(1, 7):
    row[f"BILL_AMT{i}"] = left.number_input(f"📄 BILL_AMT{i}", -500_000, 2_000_000, 10_000, step=1_000)
    row[f"PAY_AMT{i}"] = right.number_input(f"💵 PAY_AMT{i}", 0, 2_000_000, 2_000, step=500)

if st.button("🚀 Predict"):
    # Same one-hot columns, order and scaling as training
    row["SEX_M"] = int(sex == "M")
    for c in info["feature_order"]:
        for prefix, value in (("EDUCATION_", education), ("MARRIAGE_", marriage)):
            if c.startswith(prefix):
                row[c] = int(c == prefix + value)

    X = pd.DataFrame([row])[info["feature_order"]].astype(float)
    X[info["num_cols"]] = scaler.transform(X[info["num_cols"]])
    prob = float(model.predict(X, verbose=0)[0, 0])

    st.metric("📊 Default Probability", f"{prob:.1%}")
    if prob >= info["threshold"]:
        st.error("⚠️ High Risk: the customer may default")
    else:
        st.success("✅ Low Risk: the customer is unlikely to default")
    st.caption(f"🎯 Decision threshold: {info['threshold']:.2f}")
