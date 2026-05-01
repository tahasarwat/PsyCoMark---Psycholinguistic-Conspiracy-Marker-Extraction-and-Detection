# # Installing the necessary libraries for Hugging Face, Machine Learning, and Data Handling
!pip install transformers==4.41.2 datasets==2.19.1 accelerate==0.30.1 huggingface_hub==0.23.0
!pip install numpy==1.26.4 scikit-learn pandas matplotlib seaborn
import os, json, torch, random
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score, accuracy_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_class_weight
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback
)
# setting the  seeds across all libraries to ensure reproducible results
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
set_seed(42)
# 3. LOAD DATA
from google.colab import drive
drive.mount('/content/drive')
# Load dataset and drop any missing values immediately to prevent downstream errors
file_path = "/content/drive/MyDrive/archive/semeval-2017-train.csv"
df = pd.read_csv(file_path, sep="\t")[['text', 'label']].dropna()
# PyTorch requires labels to be sequential starting from 0.
# Map sentiment: -1 (Negative) -> 0, 0 (Neutral) -> 1, 1 (Positive) -> 2
df['label'] = df['label'].map({-1: 0, 0: 1, 1: 2})
# 80/20 train-validation split
train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)
# baseline 
vectorizer = TfidfVectorizer(max_features=5000)
X_train = vectorizer.fit_transform(train_df['text'])
X_val = vectorizer.transform(val_df['text'])
y_train = train_df['label']
y_val = val_df['label']
baseline_model = LogisticRegression(max_iter=1000)
baseline_model.fit(X_train, y_train)
y_pred = baseline_model.predict(X_val)
baseline_f1 = f1_score(y_val, y_pred, average="macro")
baseline_acc = accuracy_score(y_val, y_pred)
print("\n BASELINE RESULTS")
print(classification_report(y_val, y_pred))
print("Macro F1:", baseline_f1)
# save baseline
baseline_results = {
    "macro_f1": baseline_f1,
    "accuracy": baseline_acc
}
with open("/content/drive/MyDrive/baseline_results.json", "w") as f:
    json.dump(baseline_results, f, indent=4)
#  Convert Pandas DataFrames to Hugging Face Dataset objects
train_dataset = Dataset.from_pandas(train_df.reset_index(drop=True))
val_dataset = Dataset.from_pandas(val_df.reset_index(drop=True))
# loading the tokenizer and model
MODEL_NAME = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
# Standardize text lengths: pad short sentences, truncate long ones to 128 tokens
def tokenize(batch):
    return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=128)

train_dataset = train_dataset.map(tokenize, batched=True)
val_dataset = val_dataset.map(tokenize, batched=True)
train_dataset = train_dataset.rename_column("label", "labels")
val_dataset = val_dataset.rename_column("label", "labels")
# Convert python lists to PyTorch tensors so the model can process them
train_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
val_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=3)
#  calculating weights 
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(train_df["label"]),
    y=train_df["label"]
)
class_weights = torch.tensor(class_weights, dtype=torch.float)
from torch.nn import CrossEntropyLoss
# function to use our custom weighted loss function
class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False):
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")
        loss_fct = CrossEntropyLoss(weight=class_weights.to(model.device))
        loss = loss_fct(logits, labels)
        return (loss, outputs) if return_outputs else loss
#calculate F1 and Accuracy 
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {
        "f1": f1_score(labels, preds, average="macro"),
        "accuracy": accuracy_score(labels, preds)
    }
# TRAINING CONFIGURATION  
training_args = TrainingArguments(
    output_dir="./results",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=4,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    greater_is_better=True,
    logging_dir="./logs",
    fp16=torch.cuda.is_available(),
    report_to="none"
)
trainer = WeightedTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]
)
print("\n Training BERT...")
trainer.train()
# 12. EVALUATION
pred_output = trainer.predict(val_dataset)
y_pred = np.argmax(pred_output.predictions, axis=1)
y_true = pred_output.label_ids
bert_f1 = f1_score(y_true, y_pred, average="macro")
bert_acc = accuracy_score(y_true, y_pred)
print("\n BERT RESULTS")
print(classification_report(y_true, y_pred))
print("Macro F1:", bert_f1)
# 13. SAVE RESULTS
results = {
    "macro_f1": bert_f1,
    "accuracy": bert_acc
}
with open("/content/drive/MyDrive/bert_results.json", "w") as f:
    json.dump(results, f, indent=4)
# 14. SAVE MODEL
save_model_path = "/content/drive/MyDrive/bert_model"
save_tokenizer_path = "/content/drive/MyDrive/bert_tokenizer"
model.save_pretrained(save_model_path)
tokenizer.save_pretrained(save_tokenizer_path)
print(" Model saved")
# 15. FINAL COMPARISON
print("\n FINAL COMPARISON")
print(f"Baseline F1: {baseline_f1:.3f}")
print(f"BERT F1:     {bert_f1:.3f}")
# DATASET STATS (ADD THIS TO YOUR CODE)
print("Dataset Statistics:")
print("Total samples:", len(df))
print("Train samples:", len(train_df))
print("Validation samples:", len(val_df))
print("\nClass Distribution:")
print(df['label'].value_counts(normalize=True))
def run_experiment(name, use_weights=True, epochs=2, sample_frac=1.0):
    print(f"\n Running Experiment: {name}")
    # SAMPLE DATA
    if sample_frac < 1.0:
        sampled_df = train_df.sample(frac=sample_frac, random_state=42)
    else:
        sampled_df = train_df
    train_ds = Dataset.from_pandas(sampled_df.reset_index(drop=True))
    val_ds = Dataset.from_pandas(val_df.reset_index(drop=True))
    train_ds = train_ds.map(tokenize, batched=True)
    val_ds = val_ds.map(tokenize, batched=True)
    train_ds = train_ds.rename_column("label", "labels")
    val_ds = val_ds.rename_column("label", "labels")
    train_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    val_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=3)
    # TRAINER
    if use_weights:
        trainer_cls = WeightedTrainer
    else:
        trainer_cls = Trainer
    args = TrainingArguments(
        output_dir=f"./{name}",
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=epochs,
        evaluation_strategy="epoch",
        save_strategy="no",
        logging_dir="./logs",
        report_to="none"
    )
    trainer = trainer_cls(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics
    )
    trainer.train()
    preds = trainer.predict(val_ds)
    y_pred = np.argmax(preds.predictions, axis=1)
    y_true = preds.label_ids
    f1 = f1_score(y_true, y_pred, average="macro")
    print(f"{name} F1: {f1:.4f}")
    return f1
results = {}
# 1. FULL MODEL (baseline BERT)
results["Full Model"] = run_experiment("full", True, 4, 1.0)
# 2. NO CLASS WEIGHTS
results["No Weights"] = run_experiment("no_weights", False, 4, 1.0)
# 3. LESS EPOCHS
results["2 Epochs"] = run_experiment("low_epochs", True, 2, 1.0)
# 4. SMALL DATA
results["50% Data"] = run_experiment("half_data", True, 4, 0.5)
print("\n Ablation Results")
for k,v in results.items():
    print(f"{k}: {v:.4f}")
