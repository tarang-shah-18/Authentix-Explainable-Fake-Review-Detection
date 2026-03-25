import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from preprocess_text import TextPreprocessor

class FakeReviewDetector:
    def __init__(self, model_type='logistic_regression'):
        self.preprocessor = TextPreprocessor()
        self.vectorizer = TfidfVectorizer(max_features=5000)
        
        if model_type == 'logistic_regression':
            self.model = LogisticRegression(random_state=42)
        else:
            # You could add Naive Bayes or others here
            from sklearn.naive_bayes import MultinomialNB
            self.model = MultinomialNB()

    def load_and_preprocess(self, file_path, text_column='text_'):
        """
        Loads dataset and applies preprocessing.
        Assumes CSV format.
        """
        print(f"Loading data from {file_path}...")
        df = pd.read_csv(file_path)
        
        print("Preprocessing text data (this may take a while)...")
        df['cleaned_text'] = df[text_column].apply(self.preprocessor.clean_text)
        return df

    def train(self, df, text_column='cleaned_text', label_column='label'):
        """
        Splits data, vectorizes, and trains the model.
        """
        X = df[text_column]
        y = df[label_column]

        # 1. Train-Test Split
        X_train_raw, X_test_raw, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        # 2. TF-IDF Vectorization
        print("Vectorizing text using TF-IDF...")
        X_train = self.vectorizer.fit_transform(X_train_raw)
        X_test = self.vectorizer.transform(X_test_raw)

        # 3. Model Training
        print(f"Training {type(self.model).__name__} model...")
        self.model.fit(X_train, y_train)

        # 4. Evaluation
        y_pred = self.model.predict(X_test)
        
        metrics = {
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, pos_label='CG' if 'CG' in y.values else 1),
            "Recall": recall_score(y_test, y_pred, pos_label='CG' if 'CG' in y.values else 1),
            "F1-Score": f1_score(y_test, y_pred, pos_label='CG' if 'CG' in y.values else 1)
        }
        
        print("\n--- Model Evaluation ---")
        for k, v in metrics.items():
            print(f"{k}: {v:.4f}")
        
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        return metrics

    def save_model(self, model_path='fake_review_model.pkl', vec_path='vectorizer.pkl'):
        """Saves the trained model and vectorizer."""
        joblib.dump(self.model, model_path)
        joblib.dump(self.vectorizer, vec_path)
        print(f"Model saved to {model_path} and {vec_path}")

# --- Example Usage Logic ---
if __name__ == "__main__":
    # Note: This requires the 'fake reviews.csv' from Kaggle in the same directory
    # or you can provide a custom path.
    
    DATASET_PATH = 'fake reviews.csv' # Update this path to your downloaded file
    
    try:
        detector = FakeReviewDetector()
        
        # 1. Load data
        # Kaggle dataset columns: 'category', 'rating', 'label', 'text_'
        data = detector.load_and_preprocess(DATASET_PATH, text_column='text_')
        
        # 2. Train and Evaluate
        detector.train(data, text_column='cleaned_text', label_column='label')
        
        # 3. Save
        detector.save_model()
        
    except FileNotFoundError:
        print(f"Error: Dataset not found at {DATASET_PATH}.")
        print("Please download the 'Fake Reviews Dataset' from Kaggle and place it here.")
        
        # Mocking small data for demonstration of code structure
        print("\nRunning demonstration with mock data...")
        mock_data = pd.DataFrame({
            'text_': [
                "This is a great product, highly recommend!",
                "Terrible experience, broke after one day.",
                "Fast shipping and good quality.",
                "I am a bot and this is a fake review.",
                "Completely useless item, do not buy.",
                "AI generated text for testing purposes."
            ],
            'label': ['OR', 'OR', 'OR', 'CG', 'OR', 'CG']
        })
        
        detector = FakeReviewDetector()
        mock_data['cleaned_text'] = mock_data['text_'].apply(detector.preprocessor.clean_text)
        detector.train(mock_data, text_column='cleaned_text', label_column='label')
