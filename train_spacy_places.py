# Fine-tuning spaCy for place names (GPE and LOC)

import json
import random
from pathlib import Path

import spacy
from spacy.training.example import Example
from spacy.scorer import Scorer

TRAIN_PATH = Path("location_train_data.json")
OUT_MODEL_DIR = Path("models") / "spacy_loc_tuned"
BASE_MODEL = "en_core_web_sm"
N_EPOCHS = 20
TRAIN_SPLIT = 0.8
RANDOM_SEED = 42
DROP_RATE = 0.3

# Creating the models folder
Path("models").mkdir(exist_ok=True)

# Loading the labelled data
with open(TRAIN_PATH, "r", encoding="utf-8") as f:
    ALL_DATA = json.load(f)

print(f"Loaded {len(ALL_DATA)} labelled examples")

# Splitting into train and dev sets
random.seed(RANDOM_SEED)
random.shuffle(ALL_DATA)

split = int(TRAIN_SPLIT * len(ALL_DATA))
TRAIN = ALL_DATA[:split]
DEV = ALL_DATA[split:]

print(f"Train: {len(TRAIN)}   Dev: {len(DEV)}")

# Loading the base model and its NER component
nlp = spacy.load(BASE_MODEL)
ner = nlp.get_pipe("ner")
ner.add_label("GPE")
ner.add_label("LOC")

optimizer = nlp.resume_training()

best_f1 = 0.0
best_epoch = 0

print(f"\n{'Epoch':>5}  {'Loss':>10}  {'Precision':>9}  {'Recall':>6}  {'F1':>6}")
print("-" * 48)

for epoch in range(N_EPOCHS):
    random.shuffle(TRAIN)

    # Training on every example
    losses = {}
    for text, annots in TRAIN:
        doc = nlp.make_doc(text)
        example = Example.from_dict(doc, annots)
        nlp.update([example], sgd=optimizer, losses=losses, drop=DROP_RATE)

    # Evaluating on the dev set
    dev_examples = []
    for text, annots in DEV:
        gold_doc = nlp.make_doc(text)
        example = Example.from_dict(gold_doc, annots)
        example.predicted = nlp(text)
        dev_examples.append(example)

    scores = Scorer.score_spans(dev_examples, "ents")
    p = scores["ents_p"]
    r = scores["ents_r"]
    f1 = scores["ents_f"]

    print(f"{epoch:>5}  {losses['ner']:>10.2f}  {p:>9.2f}  {r:>6.2f}  {f1:>6.2f}")

    # Saving the best epoch
    if f1 >= best_f1:
        best_f1 = f1
        best_epoch = epoch
        nlp.to_disk(OUT_MODEL_DIR)

print("-" * 48)
print(f"\nBest dev F1: {best_f1:.2f} (epoch {best_epoch})")
print(f"Model saved to: {OUT_MODEL_DIR.resolve()}")
