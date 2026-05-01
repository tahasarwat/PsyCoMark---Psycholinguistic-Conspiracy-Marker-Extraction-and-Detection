!pip install --upgrade transformers
!pip install -U transformers==4.41.2 huggingface_hub==0.23.0
!pip install sympy==1.12
!pip uninstall -y transformers accelerate peft bitsandbytes huggingface_hub
!pip install transformers==4.41.2 datasets==2.19.1 accelerate==0.30.1 huggingface_hub==0.23.0
!pip install numpy==1.26.4

!pip install transformers datasets scikit-learn pandas numpy accelerate
!pip install transformers datasets
from google.colab import drive
drive.mount('/content/drive')
import pandas as pd
# Load the SemEval-2017 dataset from Google Drive
file_path = "/content/drive/MyDrive/archive/semeval-2017-train.csv"
df = pd.read_csv(file_path, sep="\t")
# Keep only required columns (important)
df = df[['text', 'label']]
# Remove missing values
df = df.dropna()
# Reset index

df = df.reset_index(drop=True)
print(df.head())
print(df['label'].value_counts())
text_column = "text"
label_column = "label"
df[label_column] = df[label_column].map({-1: 0, 0: 1, 1: 2})
from sklearn.model_selection import train_test_split
train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)
from sklearn.feature_extraction.text import TfidfVectorizer
vectorizer = TfidfVectorizer(max_features=5000)
X_train = vectorizer.fit_transform(train_df[text_column])
X_val = vectorizer.transform(val_df[text_column])
y_train = train_df[label_column]
y_val = val_df[label_column]
from sklearn.linear_model import LogisticRegression
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
from sklearn.metrics import classification_report, f1_score
y_pred = model.predict(X_val)
print("TF-IDF Baseline Results:")
print(classification_report(y_val, y_pred))
print("Macro F1:", f1_score(y_val, y_pred, average="macro"))
from sklearn.metrics import classification_report, f1_score
import json
y_pred = model.predict(X_val)
report = classification_report(y_val, y_pred, output_dict=True)
macro_f1 = f1_score(y_val, y_pred, average="macro")
results = {
    "classification_report": report,
    "macro_f1": macro_f1
}
with open("/content/drive/MyDrive/baseline_results.json", "w") as f:
    json.dump(results, f, indent=4)
print("Saved baseline results with Macro F1:", macro_f1)
from transformers import AutoTokenizer, AutoModelForSequenceClassification
# Model 1: BERT
model_name = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=3
)
print("Loaded BERT model")
# Model 2: RoBERTa (for comparison)
model_name_2 = "roberta-base"
tokenizer_2 = AutoTokenizer.from_pretrained(model_name_2)
model_2 = AutoModelForSequenceClassification.from_pretrained(
    model_name_2,
    num_labels=3
)
print("Loaded RoBERTa model")
from sklearn.model_selection import train_test_split
train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)
from datasets import Dataset
# Convert to HuggingFace dataset
train_dataset = Dataset.from_pandas(train_df)
val_dataset = Dataset.from_pandas(val_df)
# ---------------- BERT Tokenization ----------------
def tokenize_bert(batch):
    return tokenizer(
        batch[text_column],
        truncation=True,
        padding="max_length",
        max_length=128
    )
train_dataset_bert = train_dataset.map(tokenize_bert, batched=True)
val_dataset_bert = val_dataset.map(tokenize_bert, batched=True)
train_dataset_bert = train_dataset_bert.rename_column(label_column, "labels")
val_dataset_bert = val_dataset_bert.rename_column(label_column, "labels")
train_dataset_bert.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
val_dataset_bert.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
print("BERT dataset ready")
# ---------------- RoBERTa Tokenization ----------------
def tokenize_roberta(batch):
    return tokenizer_2(
        batch[text_column],
        truncation=True,
        padding="max_length",
        max_length=128
    )
train_dataset_roberta = train_dataset.map(tokenize_roberta, batched=True)
val_dataset_roberta = val_dataset.map(tokenize_roberta, batched=True)
train_dataset_roberta = train_dataset_roberta.rename_column(label_column, "labels")
val_dataset_roberta = val_dataset_roberta.rename_column(label_column, "labels")
train_dataset_roberta.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
val_dataset_roberta.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
print("RoBERTa dataset ready")
from transformers import TrainingArguments
training_args = TrainingArguments(
    output_dir="./results",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=4,  #  important improvement
    evaluation_strategy="epoch",  #  correct name
    save_strategy="epoch",
    logging_dir="./logs",
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    greater_is_better=True,
)
from datasets import Dataset
# Convert to HuggingFace dataset (clean)
train_dataset = Dataset.from_pandas(train_df.reset_index(drop=True))
val_dataset = Dataset.from_pandas(val_df.reset_index(drop=True))
# ---------------- BERT ----------------
def tokenize_bert(batch):
    return tokenizer(
        batch[text_column],
        truncation=True,
        padding="max_length",
        max_length=128
    )
train_dataset_bert = train_dataset.map(tokenize_bert, batched=True)
val_dataset_bert = val_dataset.map(tokenize_bert, batched=True)
# Safe rename
if label_column in train_dataset_bert.column_names:
    train_dataset_bert = train_dataset_bert.rename_column(label_column, "labels")
if label_column in val_dataset_bert.column_names:
    val_dataset_bert = val_dataset_bert.rename_column(label_column, "labels")
train_dataset_bert.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
val_dataset_bert.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
print("BERT dataset ready")
# ---------------- RoBERTa ----------------
def tokenize_roberta(batch):
    return tokenizer_2(
        batch[text_column],
        truncation=True,
        padding="max_length",
        max_length=128
    )
train_dataset_roberta = train_dataset.map(tokenize_roberta, batched=True)
val_dataset_roberta = val_dataset.map(tokenize_roberta, batched=True)
# Safe rename
if label_column in train_dataset_roberta.column_names:
    train_dataset_roberta = train_dataset_roberta.rename_column(label_column, "labels")
if label_column in val_dataset_roberta.column_names:
    val_dataset_roberta = val_dataset_roberta.rename_column(label_column, "labels")
train_dataset_roberta.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
val_dataset_roberta.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
print("RoBERTa dataset ready")
import os
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
from sklearn.metrics import f1_score
import numpy as np
import torch
from sklearn.utils.class_weight import compute_class_weight
from torch.nn import CrossEntropyLoss
from transformers import Trainer, TrainingArguments
# ---------------- METRICS ----------------
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {"f1": f1_score(labels, preds, average="macro")}
# ---------------- CLASS WEIGHTS ----------------
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(train_df[label_column]),
    y=train_df[label_column]
)
class_weights = torch.tensor(class_weights, dtype=torch.float)
# ---------------- CUSTOM TRAINER ----------------
class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False):
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")
        loss_fct = CrossEntropyLoss(weight=class_weights.to(model.device))
        loss = loss_fct(logits.view(-1, model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss
# ---------------- TRAINING ARGS (FAST MODE) ----------------
training_args = TrainingArguments(
    output_dir="./results",
    learning_rate=2e-5,
    per_device_train_batch_size=16,   # faster
    per_device_eval_batch_size=16,
    num_train_epochs=2,               # faster (you can increase later)
    evaluation_strategy="epoch",
    save_strategy="no",               # no checkpoint saving → faster
    logging_dir="./logs",
    fp16=torch.cuda.is_available(),   # auto GPU optimization
    dataloader_num_workers=2,
    report_to="none"                  # disable wandb
)
# ---------------- TRAIN BERT ONLY (FAST) ----------------
print("Training BERT...")
trainer = WeightedTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset_bert,
    eval_dataset=val_dataset_bert,
    compute_metrics=compute_metrics
)
trainer.train()
# ---------------- OPTIONAL: TRAIN ROBERTA (RUN LATER) ----------------
run_roberta = False   #  change to True ONLY when needed
if run_roberta:
    print("Training RoBERTa...")
    trainer_2 = WeightedTrainer(
        model=model_2,
        args=training_args,
        train_dataset=train_dataset_roberta,
        eval_dataset=val_dataset_roberta,
        compute_metrics=compute_metrics
    )
    trainer_2.train()
import numpy as np
from sklearn.metrics import classification_report, f1_score, accuracy_score
print("Evaluating BERT on validation set...")
# Run prediction
pred_output = trainer.predict(val_dataset_bert)
# Raw logits → predicted class ids
y_pred = np.argmax(pred_output.predictions, axis=1)
y_true = pred_output.label_ids
# Full classification report
print("\nClassification Report:")
print(classification_report(y_true, y_pred, digits=4))
# Key metrics required for report
macro_f1 = f1_score(y_true, y_pred, average="macro")
accuracy = accuracy_score(y_true, y_pred)
print("\nFinal Metrics:")
print("Accuracy:", accuracy)
print("Macro F1:", macro_f1)
import json
from sklearn.metrics import classification_report, f1_score, accuracy_score
# Build report dict from trainer outputs
report = classification_report(y_true, y_pred, output_dict=True)
# Add summary metrics (very useful for report later)
report["macro_f1"] = f1_score(y_true, y_pred, average="macro")
report["accuracy"] = accuracy_score(y_true, y_pred)
# Save to Drive
with open("/content/drive/MyDrive/bert_results.json", "w") as f:
    json.dump(report, f, indent=4)
print("Savd BERT results to Drive ")
import json
import numpy as np
from sklearn.metrics import classification_report, f1_score, accuracy_score
print("Running final BERT evaluation...")
# Predict
pred_output = trainer.predict(val_dataset_bert)
# Predictions + true labels from Trainer
y_pred = np.argmax(pred_output.predictions, axis=1)
y_true = pred_output.label_ids
# Build report dictionary
report = classification_report(y_true, y_pred, output_dict=True)
# Add summary metrics (important for report)
report["macro_f1"] = f1_score(y_true, y_pred, average="macro")
report["accuracy"] = accuracy_score(y_true, y_pred)
# Save to Drive
with open("/content/drive/MyDrive/bert_results.json", "w") as f:
    json.dump(report, f, indent=4)
print(" BERT results saved to Drive")
import os
save_path_model = "/content/drive/MyDrive/bert_model"
save_path_tokenizer = "/content/drive/MyDrive/bert_tokenizer"
os.makedirs(save_path_model, exist_ok=True)
os.makedirs(save_path_tokenizer, exist_ok=True)
model.save_pretrained(save_path_model)
tokenizer.save_pretrained(save_path_tokenizer)
print(" BERT model + tokenizer saved to Google Drive")import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import json
# ---------------- PREDICTION ----------------
preds = trainer.predict(val_dataset_bert)
y_pred = np.argmax(preds.predictions, axis=1)
y_true = preds.label_ids
# ---------------- REPORT ----------------
report = classification_report(y_true, y_pred, output_dict=True)
print(" BERT CLASSIFICATION REPORT")
for label in ['0', '1', '2']:
    label = str(label)
    print(f"Class {label}:")
    print(f"  Precision: {report[label]['precision']:.3f}")
    print(f"  Recall:    {report[label]['recall']:.3f}")
    print(f"  F1-score:  {report[label]['f1-score']:.3f}\n")
print("Overall:")
print(f"  Accuracy: {report['accuracy']:.3f}")
print(f"  Macro F1: {report['macro avg']['f1-score']:.3f}")
# ---------------- CONFUSION MATRIX ----------------
cm = confusion_matrix(y_true, y_pred)
plt.figure()
sns.heatmap(cm, annot=True, fmt='d')
plt.title("Confusion Matrix (BERT)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
# ---------------- F1 PER CLASS ----------------
f1_scores = [
    report['0']['f1-score'],
    report['1']['f1-score'],
    report['2']['f1-score']
]
classes = ['Negative', 'Neutral', 'Positive']
plt.figure()
plt.bar(classes, f1_scores)
plt.title("F1 Score per Class (BERT)")
plt.xlabel("Class")
plt.ylabel("F1 Score")
plt.show()
# ---------------- COMPARISON ----------------
try:
    with open("/content/drive/MyDrive/baseline_results.json") as f:
        baseline = json.load(f)
    baseline_f1 = baseline['macro avg']['f1-score']
    bert_f1 = report['macro avg']['f1-score']
    plt.figure()
    plt.bar(['Baseline', 'BERT'], [baseline_f1, bert_f1])
    plt.title("Model Comparison (Macro F1)")
    plt.ylabel("F1 Score")
    plt.show()
    print("\n MODEL COMPARISON")
    print(f"Baseline F1: {baseline_f1:.3f}")
    print(f"BERT F1:     {bert_f1:.3f}")
except Exception as e:
    print("\n Baseline results file not found or error:", e)
print("\n Visualization complete!")
