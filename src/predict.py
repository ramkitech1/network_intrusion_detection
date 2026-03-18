import pickle
import numpy as np


with open("model.pkl", "rb") as f:
    model, scaler, encoders = pickle.load(f)


def predict_intrusion(input_data):

   
    input_data[0] = encoders["protocol_type"].transform([input_data[0]])[0]
    input_data[1] = encoders["service"].transform([input_data[1]])[0]
    input_data[2] = encoders["flag"].transform([input_data[2]])[0]

    input_array = np.array(input_data).reshape(1, -1)

    input_scaled = scaler.transform(input_array)

    prediction = model.predict(input_scaled)

    return "Intrusion Detected..." if prediction[0] == 1 else "Normal Traffic "



sample = ["tcp", "http", "SF", 10, 5000, 2000]

print(predict_intrusion(sample))