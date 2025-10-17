from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib

app = Flask(__name__)
CORS(app)

# تحميل الموديل
model, target_names = joblib.load("model.pkl")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    features = data.get("features", [])

    if len(features) != 4:
        return jsonify({"error": "Expected 4 features"}), 400

    prediction = model.predict([features])[0]
    flower_name = target_names[prediction]
    return jsonify({"prediction": flower_name})

if __name__ == "__main__":
    app.run(debug=True)
