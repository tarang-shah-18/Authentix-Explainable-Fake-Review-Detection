from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from core.explainability import ReviewExplainer
import os
import webbrowser
from threading import Timer

app = Flask(__name__, static_url_path='', static_folder='static', template_folder='templates')
CORS(app)  # Enable CORS for frontend integration later

# Global explainer instance - loaded once on startup
try:
    # Check if model files exist
    model_path = os.path.join('models', 'fake_review_model.pkl')
    vec_path = os.path.join('models', 'vectorizer.pkl')
    
    if not os.path.exists(model_path) or not os.path.exists(vec_path):
        print(f"Warning: Model files not found at {model_path} or {vec_path}. Please train the model first.")
        explainer = None
    else:
        explainer = ReviewExplainer(
            model_path=model_path,
            vec_path=vec_path
        )
        print("Model and Explainer loaded successfully.")
except Exception as e:
    print(f"Error initializing explainer: {e}")
    explainer = None

@app.route('/', methods=['GET'])
def home():
    """Serve the index.html template."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """
    Endpoint to predict if a review is fake or genuine and provide explanations.
    Expected JSON: { "text": "..." }
    """
    if not explainer:
        return jsonify({"error": "Model not loaded on server."}), 500

    data = request.get_json()
    if not data or 'text' not in data:
        return jsonify({"error": "No text provided in request body."}), 400

    review_text = data['text']
    
    try:
        # 1. Get Authenticity Score
        auth_score = explainer.get_authenticity_score(review_text)
        
        # 2. Determine Prediction
        # If score > 50%, it's more likely to be 'Original' (Genuine)
        prediction = "genuine" if auth_score >= 50 else "fake"
        
        # 3. Get Highlighted Text
        highlighted_text = explainer.highlight_suspicious_words(review_text)
        
        # 4. Get Top Contributing Words (Optional but helpful for UI)
        explanation = explainer.get_explanation(review_text)
        top_words = explanation[:5]

        return jsonify({
            "success": True,
            "prediction": prediction,
            "authenticity_score": f"{auth_score}%",
            "highlighted_text": highlighted_text,
            "analysis": top_words
        })

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

if __name__ == '__main__':
    # Function to open browser after server starts
    def open_browser():
        webbrowser.open_new("http://127.0.0.1:5000")

    # Start Timer to open browser (short delay to let Flask start)
    # only open browser if not in reloader process to avoid double opening
    if not os.environ.get("WERKZEUG_RUN_MAIN"):
        Timer(1.5, open_browser).start()

    # Run the Flask app
    print("Starting Flask server on http://127.0.0.1:5000")
    app.run(debug=True, port=5000)
