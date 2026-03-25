import sys
from explainability import ReviewExplainer

def run_demo():
    print("="*50)
    print("   FAKE REVIEW EXPLAINABILITY DEMO   ")
    print("="*50)
    
    try:
        explainer = ReviewExplainer()
    except Exception as e:
        print(f"Error initializing explainer: {e}")
        print("Make sure 'fake_review_model.pkl' and 'vectorizer.pkl' are present.")
        return

    # Sample reviews for demonstration
    test_reviews = [
        {
            "label": "Likely Real",
            "text": "I really love this camera! The image quality is sharp and the autofocus is snappy. It's a bit heavy, but worth it for the performance. Great for wildlife photography."
        },
        {
            "label": "Likely Fake",
            "text": "This is the best product ever. I am so happy with this purchase. It is a very good product. Highly recommend to everyone. Buy it now for great results. Best best best!"
        },
        {
            "label": "Generic / Suspicious",
            "text": "Fast shipping. Good quality. I like it very much. 5 stars. Excellent service and great value for money."
        }
    ]

    for i, review in enumerate(test_reviews):
        text = review['text']
        print(f"\n--- Review #{i+1} ({review['label']}) ---")
        print(f"Original Text: \"{text}\"")
        
        # 1. Authenticity Score
        score = explainer.get_authenticity_score(text)
        print(f"Authenticity Score: {score}%")
        
        # 2. Suspicious Words Highlighted
        # (Using a simple asterisk notation for CLI)
        highlighted = explainer.highlight_suspicious_words(text)
        print(f"Analysis: {highlighted}")
        print("-" * 30)
        
        # 3. Top Explanations
        explanation = explainer.get_explanation(text)
        print("Top contributing words:")
        for item in explanation[:5]:
            impact = "Suspicious (CG)" if item['score'] < 0 else "Authentic (OR)"
            print(f"  - '{item['word']}': {item['score']:.4f} ({impact})")

    print("\n" + "="*50)
    print("Demo completed.")

if __name__ == "__main__":
    run_demo()
