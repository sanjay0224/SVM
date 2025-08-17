from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load model
model_data = joblib.load("model.pkl")
model = model_data["model"]
label_encoder = model_data["label_encoder"]

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    if request.method == "POST":
        height = float(request.form["height"])
        weight = float(request.form["weight"])

        pred = model.predict([[height, weight]])[0]
        prediction = label_encoder.inverse_transform([pred])[0]

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
