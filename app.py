from flask import Flask, request, render_template_string
import joblib
import re
import string
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("stopwords")
nltk.download("wordnet")


STOPWORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()

tfidf = joblib.load("Models/tfidf_vectorizer.pkl")
model = joblib.load("Models/sentiment_model.pkl")


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-z']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    tokens = word_tokenize(text)
    NEGATION_WORDS = {"not", "no", "never", "n't"}

    cleaned = []
    for tok in tokens:
        if tok in STOPWORDS and tok not in NEGATION_WORDS:
            continue
        lemma = LEMMATIZER.lemmatize(tok)
        cleaned.append(lemma)

    return " ".join(cleaned)


app = Flask(__name__)

HTML_PAGE = """
<!DOCTYPE html>
<html>
<head>
    <title>IMDb Sentiment Studio</title>
    <style>
        * { box-sizing: border-box; }
        body {
            margin: 0;
            padding: 0;
            font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
            background: radial-gradient(circle at top, #2c3e50 0, #000 60%);
            color: #f5f5f5;
            display: flex;
            justify-content: center;
            align-items: center;
            min-height: 100vh;
        }
        .container {
            width: 100%;
            max-width: 850px;
            padding: 24px;
        }
        .card {
            background: rgba(15, 15, 25, 0.92);
            border-radius: 18px;
            padding: 26px 28px 26px;
            box-shadow: 0 20px 40px rgba(0,0,0,0.7);
            border: 1px solid rgba(255,255,255,0.05);
            backdrop-filter: blur(14px);
        }
        h1 {
            margin-top: 0;
            margin-bottom: 4px;
            font-size: 26px;
            letter-spacing: 0.03em;
        }
        .subtitle {
            margin: 0 0 20px 0;
            font-size: 13px;
            color: #cbd5f5;
            opacity: 0.9;
        }
        textarea {
            width: 100%;
            height: 160px;
            border-radius: 12px;
            border: 1px solid #374151;
            padding: 10px 12px;
            resize: vertical;
            font-size: 14px;
            background: rgba(17,24,39,0.9);
            color: #e5e7eb;
            outline: none;
        }
        textarea::placeholder {
            color: #6b7280;
        }
        textarea:focus {
            border-color: #6366f1;
            box-shadow: 0 0 0 1px rgba(99,102,241,0.5);
        }
        button {
            margin-top: 14px;
            padding: 10px 20px;
            border-radius: 999px;
            border: none;
            font-size: 14px;
            font-weight: 600;
            cursor: pointer;
            background: linear-gradient(135deg, #6366f1, #ec4899);
            color: white;
            box-shadow: 0 10px 20px rgba(0,0,0,0.4);
            transition: transform 0.08s ease, box-shadow 0.08s ease, filter 0.08s ease;
        }
        button:hover {
            transform: translateY(-1px);
            filter: brightness(1.05);
            box-shadow: 0 14px 28px rgba(0,0,0,0.6);
        }
        button:active {
            transform: translateY(0px) scale(0.98);
            box-shadow: 0 8px 16px rgba(0,0,0,0.5);
        }
        .result {
            margin-top: 22px;
            padding-top: 18px;
            border-top: 1px solid rgba(148,163,184,0.3);
        }
        .sentiment-line {
            display: flex;
            align-items: center;
            gap: 10px;
            font-size: 20px;
            margin-bottom: 6px;
        }
        .sentiment-badge {
            padding: 4px 10px;
            border-radius: 999px;
            font-size: 13px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.08em;
        }
        .positive-badge {
            background: rgba(16,185,129,0.15);
            color: #6ee7b7;
            border: 1px solid rgba(16,185,129,0.45);
        }
        .neutral-badge {
            background: rgba(249,115,22,0.1);
            color: #fdba74;
            border: 1px solid rgba(249,115,22,0.45);
        }
        .negative-badge {
            background: rgba(248,113,113,0.12);
            color: #fecaca;
            border: 1px solid rgba(248,113,113,0.4);
        }
        .confidence {
            font-size: 13px;
            color: #9ca3af;
            margin-bottom: 10px;
        }
        .probs {
            margin-top: 8px;
            display: flex;
            flex-direction: column;
            gap: 6px;
        }
        .prob-row {
            display: flex;
            align-items: center;
            gap: 8px;
            font-size: 12px;
            color: #e5e7eb;
        }
        .prob-row span.prob-label {
            width: 68px;
            text-transform: capitalize;
        }
        .prob-bar-bg {
            flex: 1;
            height: 10px;
            border-radius: 999px;
            background: rgba(31,41,55,0.9);
            overflow: hidden;
        }
        .prob-bar {
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg,#22c55e,#4ade80);
        }
        .prob-row.negative .prob-bar {
            background: linear-gradient(90deg,#ef4444,#fb7185);
        }
        .prob-row.neutral .prob-bar {
            background: linear-gradient(90deg,#f97316,#fb923c);
        }
        .prob-value {
            width: 52px;
            text-align: right;
            color: #9ca3af;
        }
        .footer {
            margin-top: 16px;
            font-size: 11px;
            color: #6b7280;
        }
        .emoji {
            font-size: 26px;
        }
    </style>
</head>
<body>
<div class="container">
  <div class="card">
    <h1>IMDb Sentiment Studio</h1>
    <p class="subtitle">Paste a movie review and let the NLP model decide if it's a hit or a flop.</p>

    <form method="POST">
        <textarea name="review" placeholder="E.g. &quot;The storyline was amazing and the acting was brilliant!&quot;">{{ review_text }}</textarea><br>
        <button type="submit">Analyze Sentiment</button>
    </form>

    {% if prediction %}
    <div class="result">
        <div class="sentiment-line">
            {% if prediction == 'positive' %}
                <span class="emoji">😄</span>
                <span class="sentiment-badge positive-badge">POSITIVE</span>
            {% elif prediction == 'neutral' %}
                <span class="emoji">😐</span>
                <span class="sentiment-badge neutral-badge">NEUTRAL</span>
            {% else %}
                <span class="emoji">😡</span>
                <span class="sentiment-badge negative-badge">NEGATIVE</span>
            {% endif %}
        </div>

        <p class="confidence">Model confidence: {{ confidence }}%</p>

        <div class="probs">
            {% for item in probs %}
            <div class="prob-row {{ item.label }}">
                <span class="prob-label">{{ item.label }}</span>
                <div class="prob-bar-bg">
                    <div class="prob-bar" style="width: {{ item.prob }}%;"></div>
                </div>
                <span class="prob-value">{{ item.prob }}%</span>
            </div>
            {% endfor %}
        </div>

        <div class="footer">
            Trained on IMDb movie reviews using TF-IDF + Logistic Regression (3-class sentiment).
        </div>
    </div>
    {% endif %}
  </div>
</div>
</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    review_text = ""
    confidence = None
    probs_view = []

    if request.method == "POST":
        review_text = request.form.get("review", "")
        if review_text.strip():
            cleaned = clean_text(review_text)
            vector = tfidf.transform([cleaned])
            prediction = model.predict(vector)[0]

            # Probabilities per class
            proba = model.predict_proba(vector)[0]
            labels = model.classes_
            max_prob = float(proba.max()) * 100
            confidence = round(max_prob, 1)

            for label, p in zip(labels, proba):
                probs_view.append({
                    "label": label,
                    "prob": round(float(p) * 100, 1)
                })

            # sort so highest prob goes first
            probs_view = sorted(probs_view, key=lambda x: x["prob"], reverse=True)

    return render_template_string(
        HTML_PAGE,
        prediction=prediction,
        review_text=review_text,
        confidence=confidence,
        probs=probs_view
    )


if __name__ == "__main__":
    app.run(debug=True)
