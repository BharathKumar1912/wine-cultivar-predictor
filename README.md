# Wine Cultivar Predictor

A Streamlit app that predicts a wine's grape cultivar from 13 chemical measurements.

**Live app:** add your link here

## Run locally
    pip install -r requirements.txt
    python train.py
    streamlit run app.py

## How it works
- `train.py` trains a random forest on the scikit-learn Wine dataset (178 samples) and saves `model.joblib`.
- `app.py` loads the model once (cached), takes slider input limited to the training range, and shows the prediction.

Deployed with Python 3.12.

## Screenshot
Add your prediction screenshot here.
