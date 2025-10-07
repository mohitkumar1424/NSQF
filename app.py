# app.py
from flask import Flask, request, jsonify
import joblib
import re
import string
import nltk

# Ensure stopwords are downloaded (no spam message)
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

from nltk.corpus import stopwords

# Load your model and vectorizer
model = joblib.load('nsqf_classifier.pkl')
vectorizer = joblib.load('tfidf_vectorizer.pkl')
stop_words = set(stopwords.words('english'))

# Text cleaning function
def clean_text(text):
    text = str(text).lower()
    text = re.sub(f"[{re.escape(string.punctuation)}]", "", text)
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)

# Initialize Flask app
app = Flask(__name__)

# Home route
@app.route('/')
def home():
    return "NSQF Model API is running! Use /predict to get predictions."

# Prediction route
@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    if 'text' not in data:
        return jsonify({"error": "Please provide 'text' in JSON body"}), 400
    
    clean = clean_text(data['text'])
    features = vectorizer.transform([clean])
    pred = model.predict(features)
    # Prepare probability output if available
    probs = None
    classes = None
    if hasattr(model, 'predict_proba'):
        try:
            prob_arr = model.predict_proba(features)[0]
            # model.classes_ aligns with prob_arr
            classes = model.classes_.tolist() if hasattr(model, 'classes_') else list(range(len(prob_arr)))
            probs = {str(c): float(p) for c, p in zip(classes, prob_arr)}
        except Exception:
            probs = None

    return jsonify({
        "cleaned_text": clean,
        "predicted_nsqf_level": int(pred[0]),
        "probabilities": probs,
        "classes": classes
    })

# Run the app locally
if __name__ == "__main__":
    app.run(debug=True)
