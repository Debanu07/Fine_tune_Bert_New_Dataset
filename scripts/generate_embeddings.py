import pandas as pd
import torch

from transformers import BertTokenizer, BertModel
from tqdm import tqdm

# ==========================================
# Load Fine-Tuned Model
# ==========================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using Device:", device)

tokenizer = BertTokenizer.from_pretrained(
    "models/fine_tuned_bert"
)

model = BertModel.from_pretrained(
    "models/fine_tuned_bert"
)

model.to(device)
model.eval()

# ==========================================
# Function
# ==========================================

def generate_embeddings(txt_file, output_csv):

    texts = []
    labels = []

    with open(txt_file, "r", encoding="utf-8") as f:

        for line in f:

            line = line.strip()

            if ";" not in line:
                continue

            text, label = line.rsplit(";", 1)

            texts.append(text)
            labels.append(label)

    print(f"\nLoaded {len(texts)} samples from {txt_file}")

    batch_size = 32

    all_embeddings = []

    for i in tqdm(
        range(0, len(texts), batch_size)
    ):

        batch_texts = texts[i:i+batch_size]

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

            outputs = model(**inputs)

        cls_embeddings = (
            outputs.last_hidden_state[:, 0, :]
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

    print(f"\nSaved: {output_csv}")

# ==========================================
# Generate Train Embeddings
# ==========================================

generate_embeddings(
    "data/train.txt",
    "embeddings/train_embeddings.csv"
)

# ==========================================
# Generate Test Embeddings
# ==========================================

generate_embeddings(
    "data/test.txt",
    "embeddings/test_embeddings.csv"
)

print("\nAll embeddings generated successfully!")