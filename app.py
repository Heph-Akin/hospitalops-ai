"""Dashboard. Run with: streamlit run app.py"""
import pandas as pd
import streamlit as st

from hospitalops import capacity, config, evaluate, series

st.set_page_config(page_title="HospitalOps", layout="wide")
st.title("HospitalOps: A&E demand forecasting")
st.warning("Research prototype. Not for operational or clinical decisions.")

upload = st.sidebar.file_uploader("Tidy CSV (date + monthly counts)", type="csv")
if upload:
    frame = pd.read_csv(upload, parse_dates=["date"]).set_index("date")
    column = st.sidebar.selectbox("Series", list(frame.columns))
    y = series.validate(frame[column])
else:
    y = series.synthetic()
    st.info("Showing SYNTHETIC data. Upload a processed NHS CSV to use real figures.")

model = st.sidebar.selectbox("Model", ["seasonal_naive", "sarima", "ets", "lightgbm", "naive"])
forecast = evaluate.forecast(y, model)
st.subheader(f"Next {config.HORIZON} months")
st.line_chart(pd.DataFrame({"observed": y.iloc[-48:], "forecast": forecast}))
st.dataframe(forecast.round().rename("forecast"))

st.subheader("Capacity scenario (SIMULATED)")
st.caption("Bed counts, hospital share and length of stay are assumptions, not data.")
left, mid, right = st.columns(3)
share = left.slider("Hospital share of this series (%)", 0.1, 2.0, 0.5) / 100
los = mid.slider("Mean length of stay (days)", 1.0, 15.0, 5.0)
beds = right.number_input("Beds", 10, 5000, 500)
use = st.checkbox("The selected series is emergency admissions")
if use:
    result = capacity.simulate(float(forecast.iloc[0]), hospital_share=share, mean_los=los, beds=int(beds))
    st.metric("Chance occupancy exceeds beds on any day", f"{result['probability_any_day_over_capacity']:.0%}")
    st.line_chart(result["daily"])
else:
    st.caption("Tick the box only for an admissions series; attendances are not admissions.")
