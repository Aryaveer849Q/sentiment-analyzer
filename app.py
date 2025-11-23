from flask import Flask, render_template_string, request
import joblib
import os

app = Flask(__name__)

# -------------------------------
# Load Model + Vectorizer
# -------------------------------
MODEL_PATH = "model/sentiment_model.pkl"
VEC_PATH = "model/vectorizer.pkl"

model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VEC_PATH)

# -------------------------------
# HTML Template
# -------------------------------
HTML = """
<!DOCTYPE html>
<html>
<head>
<title>Sentiment Analyzer</title>
<style>
body {
    background: #f1f1f1;
    font-family: Arial;
    padding: 40px;
}
.container {
    width: 480px;
    margin: auto;
    background: white;
    padding: 25px;
    border-radius: 12px;
    box-shadow: 0 0 12px rgba(0,0,0,0.15);
}
textarea {
    width: 100%;
    height: 120px;
    padding: 12px;
    border-radius: 8px;
    border: 1px solid #aaa;
}
button {
    margin-top: 10px;
    padding: 10px 20px;
    background: black;
    color: white;
    border: none;
    border-radius: 8px;
    cursor: pointer;
}
.result {
    margin-top: 20px;
    padding: 10px;
    font-size: 22px;
    font-weight: bold;
}
</style>
</head>
<body>

<div class="container">
<h2>Movie Review Sentiment Analyzer</h2>

<form method="POST">
<textarea name="review" placeholder="Type your movie review here..."></textarea>
<button type="submit">Analyze</button>
</form>

{% if result %}
<div class="result">Prediction: {{ result }}</div>
{% endif %}
</div>

</body>
</html>
"""

# -------------------------------
# Flask Main Route
# -------------------------------
@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    if request.method == "POST":
        text = request.form["review"]
        vectorized = vectorizer.transform([text])
        result = model.predict(vectorized)[0]
    return render_template_string(HTML, result=result)

app.run(debug=True)
