from flask import Flask, render_template, request
import pickle
from textblob import TextBlob

app = Flask(__name__)


model = pickle.load(open("templates/churn_model.pkl", "rb"))
scaler = pickle.load(open("templates/scaler.pkl", "rb"))


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    
    tenure = float(request.form["tenure"])
    monthly = float(request.form["monthly"])
    total = float(request.form["total"])
    feedback = request.form["feedback"]

    
    data = scaler.transform([[tenure, monthly, total]])

    
    prediction = model.predict(data)[0]

    
    prob = model.predict_proba(data)[0][1]
    probability = round(prob * 100, 2)

    
    if prediction ==1:
        churn = "Yes"
    else:
        churn = "No"

    
    polarity = TextBlob(feedback).sentiment.polarity

    if polarity > 0:
        sentiment = "Positive"
        feedback_num = 1
    else:
        sentiment = "Negative"
        feedback_num = 0

    
    if probability > 70:
        risk = "HIGH"
    elif probability > 40:
        risk = "MEDIUM"
    else:
        risk = "LOW"

    
    discount = "0%"

    if churn == "Yes":
        if feedback_num == 0:
            discount = "50%"
        else:
            discount = "20%"
            
    elif risk =="MEDIUM":
            discount="10%"

    return render_template(
        "index.html",
        churn=churn,
        probability=probability,
        sentiment=sentiment,
        risk=risk,
        discount=discount
    )


if __name__ == "__main__":
    app.run(debug=True)