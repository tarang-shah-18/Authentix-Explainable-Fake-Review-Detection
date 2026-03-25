# Authentix | AI-Powered Fake Review Detector

Authentix is a modern, web-based application designed to identify fraudulent product reviews using machine learning and provide transparent, word-level explainability to the user.

![Authentix Screenshot](https://github.com/TarangShah18/Authentix-Fake-Review-Detector/raw/main/static/screenshot.png) *(Note: Placeholder for actual screenshot once uploaded)*

## 🚀 Features

- **Real-time Analysis**: Instant authenticity scoring for any review text.
- **Explainable AI**: Highlights suspicious words and provides a breakdown of how the model reached its decision.
- **Unified Experience**: Single-click execution—the Flask backend serves the frontend and auto-launches the browser.
- **Modern UI**: Sleek, responsive, and glassmorphic design for an enhanced user experience.

## 🛠️ Technology Stack

- **Backend**: Python, Flask, Flask-CORS
- **Machine Learning**: Scikit-learn, NLTK, Joblib
- **Frontend**: HTML5, Vanilla CSS, JavaScript (ES6+)

## 📁 Project Structure

```
Authentix-Fake-Review-Detector/
├── app.py              # Main entry point & API
├── core/               # Core logic (Explainability & Preprocessing)
├── models/             # Pre-trained ML models (.pkl)
├── static/             # Frontend assets (CSS & JS)
├── templates/          # HTML templates (index.html)
├── data/               # Datasets (CSV)
└── scripts/            # Utility and pipeline scripts
```

## ⚙️ Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/TarangShah18/Authentix-Fake-Review-Detector.git
   cd Authentix-Fake-Review-Detector
   ```

2. **Install dependencies**:
   Ensure you have Python installed, then run:
   ```bash
   pip install flask flask-cors joblib numpy pandas scikit-learn nltk
   ```

3. **Requirements**:
   The application will automatically download the necessary NLTK resources (`punkt`, `stopwords`, `wordnet`) on first run.

## 🏃 Usage

Simply run the main application script:

```bash
python app.py
```

The server will start at `http://127.0.0.1:5000` and automatically open the application in your default web browser.

## 🧠 How it Works

Authentix uses a **Logistic Regression** model trained on a dataset of balanced genuine and computer-generated reviews. Text is preprocessed using lemmatization and stop-word removal. The **ReviewExplainer** then calculates the contribution of each word to the final probability, highlighting words that most strongly impact the "Authentic" or "Suspicious" classification.

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.

---
Built with ❤️ for transparency in AI.
