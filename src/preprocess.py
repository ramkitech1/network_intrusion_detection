import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

def load_data(path):
    df = pd.read_csv(path)
    return df


def preprocess_data(df):

    
    df = df.dropna()

    
    categorical_cols = ["protocol_type", "service", "flag"]

    encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le

    
    df["label"] = df["label"].apply(lambda x: 0 if x == "normal" else 1)

    
    X = df.drop("label", axis=1)
    y = df["label"]

   
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y, scaler, encoders