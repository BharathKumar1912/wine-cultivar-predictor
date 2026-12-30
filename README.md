# 🍷 Wine Cultivar Predictor

An interactive Machine Learning web application that predicts the grape cultivar of a wine based on its chemical properties.

## 🚀 Live Demo

[Open Wine Cultivar Predictor](https://wine-cultivar-predictor.streamlit.app/)

## 📂 GitHub Repository

[View Source Code](https://github.com/BharathKumar1912/wine-cultivar-predictor)

## 🛠️ Technologies Used

- Python
- Streamlit
- Scikit-learn
- Pandas
- Joblib
- Random Forest Classifier

## ✨ Features

- Interactive sliders for 13 wine chemical properties.
- Predicts one of three wine cultivars.
- Displays model confidence and class probabilities.
- Loads the trained model using Joblib.
- Responsive Streamlit interface.

## 📊 Dataset

Scikit-learn Wine Recognition Dataset containing 178 wine samples and 13 chemical features.

## 📁 Project Structure

```text
wine-cultivar-predictor/
├── .streamlit/
│   └── config.toml
├── screenshots/
│   └── prediction.png
├── app.py
├── train.py
├── model.joblib
├── requirements.txt
├── README.md
└── .gitignore
```

## ▶️ Run Locally

```bash
pip install -r requirements.txt
python train.py
streamlit run app.py
```

## 👨‍💻 Author

Bharath Kumar

## 📌 Project Purpose

Developed as a Machine Learning internship project to demonstrate model training, prediction, and interactive web application deployment.