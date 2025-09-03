# Credit Score Classification

This project predicts whether a loan applicant is a **Good(1)** or **Bad(0)** credit risk using machine learning.

## 🔹 Features
- Exploratory Data Analysis (EDA) in Jupyter Notebook
- Preprocessing & Feature Scaling
- Random Forest Classification
- Model persistence using Pickle
- Interactive Streamlit app for predictions

## 🔹 Setup
1. Clone repo
2. Download dataset from [Kaggle](https://www.kaggle.com/datasets/laotse/credit-risk-dataset)
3. Save it in `data/credit_risk_dataset.csv`
4. Install requirements:
   ```bash
   pip install -r requirements.txt


## Run
python -m src.model 
streamlit run app.py
