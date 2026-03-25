import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Ensure required NLTK resources are downloaded
def download_resources():
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('omw-1.4', quiet=True)

class TextPreprocessor:
    def __init__(self):
        download_resources()
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
        self.punctuation = string.punctuation

    def clean_text(self, text):
        """
        Processes a single review string through the following steps:
        - Lowercasing
        - Removing punctuation
        - Tokenization
        - Removing Stopwords
        - Lemmatization
        """
        if not isinstance(text, str):
            return ""

        # 1. Lowercasing
        text = text.lower()

        # 2. Removing Punctuation (using regex for efficiency)
        text = text.translate(str.maketrans('', '', self.punctuation))
        
        # 3. Tokenization
        tokens = word_tokenize(text)

        # 4. Removing Stopwords & 5. Lemmatization
        # We do this in one pass for efficiency
        filtered_tokens = [
            self.lemmatizer.lemmatize(word) 
            for word in tokens 
            if word not in self.stop_words
        ]

        # Return the processed tokens joined back into a string
        return " ".join(filtered_tokens)

# --- Example Usage ---
if __name__ == "__main__":
    preprocessor = TextPreprocessor()
    
    sample_review = "I absolutely LOVED this product! It was the best thing I've ever bought. Highly recommended, but the shipping was slow."
    
    print(f"Original: {sample_review}")
    print(f"Cleaned:  {preprocessor.clean_text(sample_review)}")
