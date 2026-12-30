import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Wine Cultivar Predictor", page_icon="🍷")


@st.cache_resource
def load_bundle():
    return joblib.load("model.joblib")


bundle = load_bundle()

LABELS = {
    "alcohol": "Alcohol (%)",
    "malic_acid": "Malic acid",
    "ash": "Ash",
    "alcalinity_of_ash": "Alcalinity of ash",
    "magnesium": "Magnesium",
    "total_phenols": "Total phenols",
    "flavanoids": "Flavanoids",
    "nonflavanoid_phenols": "Non-flavanoid phenols",
    "proanthocyanins": "Proanthocyanins",
    "color_intensity": "Colour intensity",
    "hue": "Hue",
    "od280/od315_of_diluted_wines": "OD280/OD315 ratio",
    "proline": "Proline",
}

st.title("Wine cultivar predictor")
st.write(
    "Move the sliders to describe a wine's chemistry. "
    "The model predicts which of three grape cultivars it came from."
)

values = {}
columns = st.columns(2)
for i, name in enumerate(bundle["features"]):
    low, high, middle = bundle["ranges"][name]
    values[name] = columns[i % 2].slider(LABELS[name], low, high, middle)

# Build the row in the exact feature order used in training.
row = pd.DataFrame([values], columns=bundle["features"])
probabilities = bundle["model"].predict_proba(row)[0]
best = probabilities.argmax()

st.subheader("Prediction")
st.success(f"{bundle['classes'][best]} ({probabilities[best]:.0%} model confidence)")
st.bar_chart(pd.DataFrame({"Probability": probabilities}, index=bundle["classes"]))
st.caption(
    f"Random forest, {bundle['accuracy']:.1%} accuracy on a small held-out test set. "
    "Data: scikit-learn Wine dataset. No user data is stored."
)
