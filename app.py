from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load model and scaler
model = joblib.load("model/breast_cancer_model.pkl")
scaler = joblib.load("model/scaler.pkl")

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None

    if request.method == "POST":
        try:
            radius = float(request.form["radius"])
            texture = float(request.form["texture"])
            perimeter = float(request.form["perimeter"])
            area = float(request.form["area"])
            smoothness = float(request.form["smoothness"])

            input_data = np.array([[radius, texture, perimeter, area, smoothness]])
            input_scaled = scaler.transform(input_data)
            result = model.predict(input_scaled)[0]

            prediction = "Benign" if result == 1 else "Malignant"

        except:
            prediction = "Invalid input. Please enter valid numbers."

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
