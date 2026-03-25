import torch
import pandas as pd
import numpy as np
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification, Trainer, TrainingArguments
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

# Ensure we use GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

class FakeReviewDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)

def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='binary')
    acc = accuracy_score(labels, preds)
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

def train_bert_model(csv_path, text_column='text_', label_column='label'):
    """
    Complete DistilBERT training pipeline.
    """
    print(f"Loading data from {csv_path}...")
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print("Dataset not found. Generating mock data for demonstration...")
        df = pd.DataFrame({
            'text_': [
                "This product is amazing, best purchase ever!",
                "Terrible quality, it broke immediately.",
                "Fast shipping and works as expected.",
                "I am a robot and this is fake.",
                "Do not buy this, it is a scam.",
                "Highly recommended by everyone!"
            ] * 10,
            'label': ['OR', 'OR', 'OR', 'CG', 'CG', 'OR'] * 10
        })

    # Convert labels to entries (0 for Real/OR, 1 for Fake/CG)
    label_map = {'OR': 0, 'CG': 1}
    df['label_idx'] = df[label_column].map(label_map)

    train_texts, val_texts, train_labels, val_labels = train_test_split(
        df[text_column].tolist(), 
        df['label_idx'].tolist(), 
        test_size=0.2, 
        random_state=42
    )

    # Load Tokenizer
    print("Loading DistilBERT tokenizer...")
    tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')

    # Tokenize data
    train_encodings = tokenizer(train_texts, truncation=True, padding=True, max_length=128)
    val_encodings = tokenizer(val_texts, truncation=True, padding=True, max_length=128)

    # Create datasets
    train_dataset = FakeReviewDataset(train_encodings, train_labels)
    val_dataset = FakeReviewDataset(val_encodings, val_labels)

    # Load Model
    print("Initializing DistilBERT model...")
    model = DistilBertForSequenceClassification.from_pretrained('distilbert-base-uncased', num_labels=2)
    model.to(device)

    # Training Arguments
    training_args = TrainingArguments(
        output_dir='./results',
        num_train_epochs=3,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        warmup_steps=100,
        weight_decay=0.01,
        logging_dir='./logs',
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
    )

    # Initialize Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
    )

    # Train
    print("Starting training...")
    trainer.train()

    # Evaluation
    print("Evaluating model...")
    eval_results = trainer.evaluate()
    print(f"Results: {eval_results}")

    # Save
    model.save_pretrained("./fine_tuned_distilbert")
    tokenizer.save_pretrained("./fine_tuned_distilbert")
    print("Model and tokenizer saved to ./fine_tuned_distilbert")

if __name__ == "__main__":
    train_bert_model('fake reviews.csv')
