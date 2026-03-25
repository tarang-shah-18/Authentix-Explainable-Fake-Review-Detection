import joblib
import numpy as np
import pandas as pd
from .preprocess_text import TextPreprocessor

class ReviewExplainer:
    def __init__(self, model_path='models/fake_review_model.pkl', vec_path='models/vectorizer.pkl'):
        """
        Initializes the explainer by loading the model and vectorizer.
        """
        try:
            self.model = joblib.load(model_path)
            self.vectorizer = joblib.load(vec_path)
            self.preprocessor = TextPreprocessor()
            
            # Get feature names (words) from the vectorizer
            self.feature_names = self.vectorizer.get_feature_names_out()
            
            # Get coefficients for Logistic Regression
            # If it's a binary classifier, it will have one row of coefficients
            self.coefficients = self.model.coef_[0]
            
            # Map features to their coefficients for quick lookup
            self.feature_importance = dict(zip(self.feature_names, self.coefficients))
            
            # Identify which class is which
            # In the Kaggle dataset, 'CG' (Computer Generated) is often the target.
            # Let's check classes if possible, but we'll assume the model is trained
            # such that positive coefficients point towards one class.
            self.classes = self.model.classes_
            
        except Exception as e:
            raise RuntimeError(f"Failed to load model or vectorizer: {e}")

    def get_explanation(self, text):
        """
        Calculates the contribution of each word in the text to the prediction.
        Returns a list of dictionaries with word and its contribution score.
        """
        # 1. Preprocess the text (same as training)
        cleaned_text = self.preprocessor.clean_text(text)
        words = cleaned_text.split()
        
        # 2. Vectorize the text to get word counts/TF-IDF values
        # We need to know which words are actually present in the vectorizer's vocabulary
        vec_text = self.vectorizer.transform([cleaned_text]).toarray()[0]
        
        explanation = []
        # Find indices of non-zero entries in the vector
        nonzero_indices = np.nonzero(vec_text)[0]
        
        for idx in nonzero_indices:
            word = self.feature_names[idx]
            # Contribution = TF-IDF value * Coefficient
            score = vec_text[idx] * self.coefficients[idx]
            explanation.append({
                'word': word,
                'score': float(score)
            })
            
        # Sort by absolute score to show most "impactful" words first
        explanation.sort(key=lambda x: abs(x['score']), reverse=True)
        return explanation

    def get_authenticity_score(self, text):
        """
        Generates a score from 0 to 100 indicating how likely the review is to be authentic (OR).
        Lower scores indicate suspicious (CG) reviews.
        """
        cleaned_text = self.preprocessor.clean_text(text)
        X = self.vectorizer.transform([cleaned_text])
        
        # Get probability estimates
        # Assuming class order might be ['CG', 'OR'] or [0, 1]
        # We want the probability of the 'OR' (Original) class.
        probs = self.model.predict_proba(X)[0]
        
        # Determine index of 'OR' class
        if 'OR' in self.classes:
            or_idx = np.where(self.classes == 'OR')[0][0]
        else:
            # Fallback for binary 0/1 where 1 is usually 'Real/Original'
            or_idx = 1
            
        authenticity_prob = probs[or_idx]
        return round(float(authenticity_prob) * 100, 2)

    def highlight_suspicious_words(self, text, threshold=0.1):
        """
        Returns the original text with suspicious words highlighted.
        Words with a high negative contribution to authenticity are highlighted.
        Note: The actual visualization might depend on the UI, here we return metadata.
        """
        explanation = self.get_explanation(text)
        
        # Identify suspicious words (those contributing towards 'CG')
        # If 'CG' is the first class (index 0) and 'OR' is the second (index 1),
        # then negative coefficients contribute towards 'CG' and positive towards 'OR'.
        # This depends on how the model was trained. 
        # For simplicity, we'll flag words with significant impact.
        
        suspicious = [item['word'] for item in explanation if item['score'] < -threshold]
        
        # Simple string-based highlighting for CLI demo
        words = text.split()
        highlighted = []
        for word in words:
            # Clean word for comparison (remove punctuation, lowercase)
            clean_word = word.lower().strip('.,!?;:"()[]{}')
            # Lemmatize if necessary to match feature names
            lemmatized_word = self.preprocessor.lemmatizer.lemmatize(clean_word)
            
            if lemmatized_word in suspicious:
                highlighted.append(f"[{word}]*")
            else:
                highlighted.append(word)
                
        return " ".join(highlighted)

# --- Example Usage Logic ---
if __name__ == "__main__":
    try:
        explainer = ReviewExplainer()
        
        sample = "This is a wonderful product! I bought it last week and it works perfectly. Best purchase ever."
        print(f"Review: {sample}")
        print(f"Authenticity Score: {explainer.get_authenticity_score(sample)}%")
        
        suspicious_sample = "I am very happy with this product. It is a great product and I recommend it to everyone. Buy it now."
        print(f"\nReview: {suspicious_sample}")
        print(f"Authenticity Score: {explainer.get_authenticity_score(suspicious_sample)}%")
        print(f"Highlighted: {explainer.highlight_suspicious_words(suspicious_sample)}")
        
    except Exception as e:
        print(f"Error: {e}")
