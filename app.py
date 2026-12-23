
from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load saved model, scaler and feature columns
model = joblib.load("models/best_model.pkl")
scaler = joblib.load("models/scaler.pkl")
feature_columns = joblib.load("models/feature_columns.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get measurements from the HTML form
        age = int(request.form["Age"])

        data = {
            "Age": age,
            "Weight": float(request.form["Weight"]),
            "Height": float(request.form["Height"]),
            "Neck": float(request.form["Neck"]),
            "Chest": float(request.form["Chest"]),
            "Abdomen": float(request.form["Abdomen"]),
            "Hip": float(request.form["Hip"]),
            "Thigh": float(request.form["Thigh"]),
            "Knee": float(request.form["Knee"]),
            "Ankle": float(request.form["Ankle"]),
            "Biceps": float(request.form["Biceps"]),
            "Forearm": float(request.form["Forearm"]),
            "Wrist": float(request.form["Wrist"])
        }

        # Create DataFrame
        df = pd.DataFrame([data])

        # Feature engineering
        df["BMI"] = (df["Weight"] / (df["Height"] ** 2)) * 703
        df["WHR"] = df["Abdomen"] / df["Hip"]
        df["WHtR"] = df["Abdomen"] / (df["Height"] * 2.54)

        # Age group encoding
        df["Age_Group"] = pd.cut(
            df["Age"],
            bins=[0, 29, 49, float("inf")],
            labels=["Young", "Middle", "Senior"]
        )

        df = pd.get_dummies(df, columns=["Age_Group"], dtype=int)

        # Match training feature columns and order
        df = df.reindex(columns=feature_columns, fill_value=0)

        # Scale input
        scaled_data = scaler.transform(df)

        # Predict
        prediction = model.predict(scaled_data)[0]

        # Get top 5 contributing features
        contributions = []

        for feature, coefficient, value in zip(
            feature_columns,
            model.coef_,
            scaled_data[0]
        ):
            contributions.append({
                "feature": feature,
                "coefficient": round(float(coefficient), 4),
                "impact": round(float(coefficient * value), 4)
            })

        # Sort by absolute impact
        top_features = sorted(
            contributions,
            key=lambda x: abs(x["impact"]),
            reverse=True
        )[:5]


       
        return render_template(
            "index.html",
            prediction=round(float(prediction), 2),
            top_features=top_features
        )


    except Exception as e:
        return f"Prediction error: {e}", 400


if __name__ == "__main__":
    app.run(debug=True)
