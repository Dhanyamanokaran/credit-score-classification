import pickle
import os

def load_model(model_path='models/credit_model.pkl'):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f'Model file not found: {model_path}')
    with open(model_path, 'rb') as f:
        model, scaler, feature_names = pickle.load(f)
    return model, scaler, feature_names
