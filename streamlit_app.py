import streamlit as st

from credit_model import get_model_accuracy, load_model, predict_risk

st.set_page_config(page_title="Credit Risk Predictor", page_icon="💳", layout="centered")

st.title("💳 Credit Risk Predictor")
st.caption("Notebook wale Random Forest model se loan default risk predict karein.")


@st.cache_resource
def get_model():
    return load_model()


model = get_model()
accuracy = get_model_accuracy()

if accuracy is not None:
    st.sidebar.metric("Model accuracy", f"{accuracy * 100:.2f}%")

st.sidebar.markdown("### Features used")
st.sidebar.write("- Age")
st.sidebar.write("- Income")
st.sidebar.write("- Loan amount")
st.sidebar.write("- Loan-to-income ratio")
st.sidebar.write("- Income per age")

with st.form("risk_form"):
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Age", min_value=18, max_value=100, value=30, step=1)
        income = st.number_input(
            "Annual income", min_value=1000, value=50000, step=1000
        )
    with col2:
        loan_amount = st.number_input(
            "Loan amount", min_value=500, value=10000, step=500
        )
    submitted = st.form_submit_button("Predict Risk", type="primary")

if submitted:
    try:
        result = predict_risk(age, income, loan_amount, model=model)
        if result["prediction"] == 1:
            st.error(f"**{result['label']}** — default chance {result['risk_probability']}%")
        else:
            st.success(
                f"**{result['label']}** — default chance {result['risk_probability']}%"
            )

        st.progress(min(result["risk_probability"] / 100, 1.0))
        m1, m2, m3 = st.columns(3)
        m1.metric("Age", int(result["features"]["age"]))
        m2.metric("Loan / Income", f"{result['features']['loan_to_income_ratio']:.2f}")
        m3.metric("Income / Age", f"{result['features']['income_per_age']:.0f}")
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
        st.info("Pehle `python credit_model.py` chala kar model train karein.")
