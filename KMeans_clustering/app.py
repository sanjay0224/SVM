from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load the trained KMeans model
with open("kmeans_model.pkl", "rb") as f:
    model = pickle.load(f)

@app.route("/", methods=["GET", "POST"])
def index():
    cluster_result = None
    if request.method == "POST":
        try:
            income = float(request.form["income"])
            spending = float(request.form["spending"])
            features = np.array([[income, spending]])
            cluster_result = model.predict(features)[0]  # Cluster number
        except:
            cluster_result = "Invalid input"
    return render_template("index.html", result=cluster_result)

if __name__ == "__main__":
    app.run(debug=True)
