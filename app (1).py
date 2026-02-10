
from flask import Flask, request, jsonify
import joblib
import numpy as np

# Load trained model
model = joblib.load("house_price_model.pkl")

app = Flask(__name__)

@app.route("/")
def home():
    return "House Price Prediction API is Running!"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    features = np.array(data["features"]).reshape(1, -1)
    prediction = model.predict(features)

    return jsonify({
        "Predicted House Price": float(prediction[0])
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
