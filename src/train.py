import pickle
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from preprocess import load_data, preprocess_data


df = load_data("dataset/nsl_kdd.csv")

X, y, scaler, encoders = preprocess_data(df)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


lr = LogisticRegression()
rf = RandomForestClassifier()

lr.fit(X_train, y_train)
rf.fit(X_train, y_train)


lr_pred = lr.predict(X_test)
rf_pred = rf.predict(X_test)

def evaluate(y_true, y_pred):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "F1": f1_score(y_true, y_pred),
    }

print("Logistic Regression:", evaluate(y_test, lr_pred))
print("Random Forest:", evaluate(y_test, rf_pred))


with open("model.pkl", "wb") as f:
    pickle.dump((rf, scaler, encoders), f)