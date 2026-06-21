import os
import joblib
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from tqdm import tqdm
from datasets import Dataset

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

from transformers import (
    BertTokenizer,
    BertForSequenceClassification,
    BertModel,
    Trainer,
    TrainingArguments
)

# =====================================================
# Create Required Folders
# =====================================================

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)
os.makedirs("embeddings", exist_ok=True)

# =====================================================
# Load Dataset from train.txt
# Format:
# sentence;label
# =====================================================

texts = []
labels = []

with open("data/train.txt", "r", encoding="utf-8") as f:

    for line in f:

        line = line.strip()

        if ";" not in line:
            continue

        text, label = line.rsplit(";", 1)

        texts.append(text)
        labels.append(label)

df = pd.DataFrame({
    "statement": texts,
    "status": labels
})

print("\nDataset Size:", len(df))

# =====================================================
# Encode Labels
# =====================================================

label_encoder = LabelEncoder()

df["label"] = label_encoder.fit_transform(
    df["status"]
)

num_labels = len(
    df["label"].unique()
)

print("\nClasses Found:")
print(label_encoder.classes_)

joblib.dump(
    label_encoder,
    "models/label_encoder.pkl"
)

# =====================================================
# Train Validation Split
# =====================================================

train_texts, val_texts, train_labels, val_labels = train_test_split(
    df["statement"].tolist(),
    df["label"].tolist(),
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)

print("\nTrain Samples:", len(train_texts))
print("Validation Samples:", len(val_texts))

# =====================================================
# Tokenizer
# =====================================================

tokenizer = BertTokenizer.from_pretrained(
    "bert-base-uncased"
)

def tokenize_function(examples):

    return tokenizer(
        examples["text"],
        padding="max_length",
        truncation=True,
        max_length=128
    )

# =====================================================
# Convert to HuggingFace Dataset
# =====================================================

train_dataset = Dataset.from_dict({
    "text": train_texts,
    "label": train_labels
})

val_dataset = Dataset.from_dict({
    "text": val_texts,
    "label": val_labels
})

train_dataset = train_dataset.map(
    tokenize_function,
    batched=True
)

val_dataset = val_dataset.map(
    tokenize_function,
    batched=True
)

train_dataset.set_format(
    type="torch",
    columns=[
        "input_ids",
        "attention_mask",
        "label"
    ]
)

val_dataset.set_format(
    type="torch",
    columns=[
        "input_ids",
        "attention_mask",
        "label"
    ]
)

# =====================================================
# Load BERT
# =====================================================

model = BertForSequenceClassification.from_pretrained(
    "bert-base-uncased",
    num_labels=num_labels
)

# =====================================================
# Metrics
# =====================================================

def compute_metrics(pred):

    logits, labels = pred

    predictions = np.argmax(
        logits,
        axis=-1
    )

    accuracy = accuracy_score(
        labels,
        predictions
    )

    return {
        "accuracy": accuracy
    }

# =====================================================
# Training Arguments
# =====================================================

training_args = TrainingArguments(
    output_dir="./results",

    num_train_epochs=10,

    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,

    weight_decay=0.01,

    eval_strategy="epoch",
    save_strategy="epoch",

    load_best_model_at_end=True,

    metric_for_best_model="eval_loss",
    greater_is_better=False,

    logging_steps=100,

    report_to="none"
)

# =====================================================
# Trainer
# =====================================================

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics
)

# =====================================================
# Fine Tune BERT
# =====================================================

print("\nStarting Fine-Tuning...\n")

trainer.train()

# =====================================================
# Best Checkpoint Information
# =====================================================

print("\nBest Checkpoint:")
print(
    trainer.state.best_model_checkpoint
)

print("\nBest Validation Loss:")
print(
    trainer.state.best_metric
)

# =====================================================
# Final Evaluation
# =====================================================

results = trainer.evaluate()

print("\nFinal Validation Results")
print(results)

with open(
    "results/final_metrics.txt",
    "w"
) as f:

    f.write(
        str(results)
    )

# =====================================================
# Loss Curve
# =====================================================

logs = trainer.state.log_history

train_steps = []
train_loss = []

val_steps = []
val_loss = []

for log in logs:

    if "loss" in log:

        train_steps.append(
            log["step"]
        )

        train_loss.append(
            log["loss"]
        )

    if "eval_loss" in log:

        val_steps.append(
            log["step"]
        )

        val_loss.append(
            log["eval_loss"]
        )

plt.figure(
    figsize=(10, 6)
)

plt.plot(
    train_steps,
    train_loss,
    label="Training Loss"
)

plt.plot(
    val_steps,
    val_loss,
    label="Validation Loss"
)

plt.xlabel("Training Steps")
plt.ylabel("Loss")
plt.title(
    "Training vs Validation Loss"
)

plt.legend()
plt.grid(True)

plt.savefig(
    "results/loss_curve.png"
)

plt.show()

# =====================================================
# Save Best Model
# =====================================================

save_path = "models/fine_tuned_bert"

model.save_pretrained(
    save_path
)

tokenizer.save_pretrained(
    save_path
)

print(
    "\nBest Fine-Tuned Model Saved!"
)

# =====================================================
# Load Fine-Tuned Model
# =====================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print(
    "\nUsing Device:",
    device
)

embedding_model = BertModel.from_pretrained(
    save_path
)

embedding_model.to(device)
embedding_model.eval()

# =====================================================
# Embedding Function
# =====================================================

def generate_embeddings(
    txt_file,
    output_csv
):

    texts = []
    labels = []

    with open(
        txt_file,
        "r",
        encoding="utf-8"
    ) as f:

        for line in f:

            line = line.strip()

            if ";" not in line:
                continue

            text, label = line.rsplit(
                ";",
                1
            )

            texts.append(text)
            labels.append(label)

    print(
        f"\nLoaded {len(texts)} samples from {txt_file}"
    )

    batch_size = 64

    all_embeddings = []

    for i in tqdm(
        range(
            0,
            len(texts),
            batch_size
        )
    ):

        batch_texts = texts[
            i:i+batch_size
        ]

        inputs = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128
        )

        inputs = {
            k: v.to(device)
            for k, v in inputs.items()
        }

        with torch.no_grad():

            outputs = embedding_model(
                **inputs
            )

        cls_embeddings = (
            outputs.last_hidden_state[
                :, 0, :
            ]
        )

        all_embeddings.append(
            cls_embeddings.cpu()
        )

    final_embeddings = torch.cat(
        all_embeddings,
        dim=0
    ).numpy()

    embedding_df = pd.DataFrame(
        final_embeddings
    )

    embedding_df.insert(
        0,
        "statement",
        texts
    )

    embedding_df["status"] = labels

    embedding_df.to_csv(
        output_csv,
        index=False
    )

    print(
        f"\nSaved -> {output_csv}"
    )

# =====================================================
# Generate Train Embeddings
# =====================================================

generate_embeddings(
    "data/train.txt",
    "embeddings/train_embeddings.csv"
)

# =====================================================
# Generate Test Embeddings
# =====================================================

generate_embeddings(
    "data/test.txt",
    "embeddings/test_embeddings.csv"
)

print(
    "\nEmbeddings Generated Successfully!"
)