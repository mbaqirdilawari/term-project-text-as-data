# Contextual BERT embeddings for every "trade"

import json
from pathlib import Path

import torch
from transformers import BertTokenizer, BertModel

MODEL_NAME = "bert-base-uncased"

# Loading the model
tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
model = BertModel.from_pretrained(MODEL_NAME)
model.eval()
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
print(f"Loaded {MODEL_NAME} on {device}")

# Loading the trade contexts
with open(Path("data") / "trade_occurrences.json", "r", encoding="utf-8") as f:
    trade_occurrences = json.load(f)

print(f"Loaded {len(trade_occurrences)} trade contexts.\n")


def get_word_embedding(sentence, target_word, tokenizer, model):
    inputs = tokenizer(sentence, return_tensors="pt", truncation=True, max_length=512)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0].cpu())

    # Rebuilding words from subword tokens to find the target
    target_lower = target_word.lower()
    target_indices = []
    current_word = ""
    current_indices = []

    for idx, token in enumerate(tokens):
        if token in ["[CLS]", "[SEP]", "[PAD]"]:
            if current_word == target_lower and current_indices:
                target_indices = current_indices
                break
            current_word = ""
            current_indices = []
            continue

        if token.startswith("##"):
            current_word += token[2:]
            current_indices.append(idx)
        else:
            if current_word == target_lower and current_indices:
                target_indices = current_indices
                break
            current_word = token
            current_indices = [idx]

    if not target_indices and current_word == target_lower and current_indices:
        target_indices = current_indices

    if not target_indices:
        return None

    with torch.no_grad():
        outputs = model(**inputs)

    hidden_states = outputs.last_hidden_state[0].cpu()
    return hidden_states[target_indices].mean(dim=0).numpy()


# Extracting one embedding per context
embeddings = []
metadata = []

for i, occ in enumerate(trade_occurrences):
    emb = get_word_embedding(occ["context"], occ["match"], tokenizer, model)
    if emb is not None:
        embeddings.append(emb.tolist())
        metadata.append(
            {
                "occ_index": i,
                "filename": occ["filename"],
                "match": occ["match"],
                "context": occ["context"],
            }
        )
    if (i + 1) % 500 == 0:
        print(f"  Processed {i + 1}/{len(trade_occurrences)}...")

print(
    f"\nExtracted {len(embeddings)} embeddings out of {len(trade_occurrences)} contexts."
)

# Saving
with open(Path("data") / "trade_embeddings.json", "w", encoding="utf-8") as f:
    json.dump({"embeddings": embeddings, "metadata": metadata}, f, ensure_ascii=False)

print("Saved data/trade_embeddings.json")
