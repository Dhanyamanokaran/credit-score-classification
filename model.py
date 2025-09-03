import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from src.preprocessing import preprocess_data

def train_and_save_model():
    data_path = "data/credit_risk_dataset.csv"
    df = pd.read_csv(data_path)

    target_col = "loan_status"
    X, y, preprocessor = preprocess_data(df, target_col=target_col)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)

    joblib.dump(model, "models/credit_model.pkl")
    joblib.dump(preprocessor, "models/scaler.pkl")

    print(" Accuracy:", model.score(X, y))
    print(" Saved model to: models/credit_model.pkl")
    print(" Saved preprocessor to: models/scaler.pkl")

if __name__ == "__main__":
    train_and_save_model()
