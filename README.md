# Authentix | AI-Powered Fake Review Detector & Explainability System

Authentix is a Flask-based NLP web application designed to detect fraudulent product reviews and provide word-level explainability showing why a review was scored as **Genuine** or **Fake**.

![Authentix Screenshot](./static/screenshot.png)

## Features

- **Real-Time Review Classification (`POST /predict`):** Accepts `{ "text": "..." }` JSON payloads and returns an authenticity probability score, binary label (`genuine` / `fake`), and word-level explanations.
- **Word-Level Explainability (`core/explainability.py`):** Uses `ReviewExplainer` to highlight terms contributing toward suspicious or authentic predictions directly in the UI.
- **NLP Preprocessing (`core/preprocess_text.py`):** Applies NLTK tokenization, stop-word removal, and WordNet lemmatization before TF-IDF vectorization (`vectorizer.pkl`) and Logistic Regression inference (`fake_review_model.pkl`).
- **Pipeline & Evaluation Scripts (`scripts/`):** Includes `model_pipeline.py`, `bert_pipeline.py`, `explain_demo.py`, and `test_api.py`.

## Technology Stack

- **Backend:** Python, Flask, Flask-CORS
- **Machine Learning & NLP:** Scikit-learn, NLTK, Joblib, NumPy, Pandas
- **Frontend:** HTML5, CSS3, Vanilla JavaScript (`templates/index.html`, `static/`)

## Repository Structure

```text
Authentix-Explainable-Fake-Review-Detection/
├── app.py                   # Flask server, / and /predict routes
├── core/
│   ├── explainability.py    # ReviewExplainer scoring & word highlighting
│   └── preprocess_text.py   # NLTK text cleaning & lemmatization
├── models/
│   ├── fake_review_model.pkl
│   └── vectorizer.pkl
├── scripts/                 # model_pipeline.py, bert_pipeline.py, explain_demo.py, test_api.py
├── static/                  # CSS, JS, screenshot.png
└── templates/index.html
```

## Getting Started

1. **Clone the repository:**
   ```bash
   git clone https://github.com/tarang-shah-18/Authentix-Explainable-Fake-Review-Detection.git
   cd Authentix-Explainable-Fake-Review-Detection
   ```

2. **Install dependencies:**
   ```bash
   pip install flask flask-cors joblib numpy pandas scikit-learn nltk
   ```
   *(Required NLTK packages such as `punkt`, `stopwords`, and `wordnet` are downloaded automatically on first run if missing.)*

3. **Run the server:**
   ```bash
   python app.py
   ```
   Starts the Flask server at `http://127.0.0.1:5000`.