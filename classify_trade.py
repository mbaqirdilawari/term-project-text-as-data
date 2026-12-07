# Weak labels and logistic regression for two meanings of "trade"

import re
import json
import random
from pathlib import Path
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score

random.seed(42)

# Loading the trade contexts and the BERT clusters
with open(Path("data") / "trade_occurrences.json", "r", encoding="utf-8") as f:
    trade_occurrences = json.load(f)

with open(Path("data") / "trade_clusters.json", "r", encoding="utf-8") as f:
    cluster_data = json.load(f)

occ_to_cluster = {}
for c in cluster_data["clusters"]:
    occ_to_cluster[c["occ_index"]] = c["cluster"]

print(f"Loaded {len(trade_occurrences)} trade contexts.\n")

# Trigger words for the weak labels
COMMERCE = {
    "merchant",
    "merchants",
    "marchant",
    "marchants",
    "merchandise",
    "merchandize",
    "marchandise",
    "marchandize",
    "commodity",
    "commodities",
    "commoditie",
    "commodities",
    "ship",
    "ships",
    "shipping",
    "traffique",
    "trafficke",
    "traffick",
    "traffic",
    "traffike",
    "exchange",
    "factor",
    "factors",
    "export",
    "exportation",
    "import",
    "importation",
    "navigation",
}

WAY_OF_LIFE = {
    "occupation",
    "occupations",
    "craft",
    "crafts",
    "craftsman",
    "craftsmen",
    "apprentice",
    "apprentices",
    "artificer",
    "artificers",
    "handicraft",
    "labour",
    "labor",
    "calling",
    "vocation",
    "profession",
    "honest",
    "idle",
    "sinne",
    "sin",
    "sinfull",
    "tradesman",
    "tradesmen",
    "liuing",
    "living",
}

ALL_TRIGGERS = COMMERCE | WAY_OF_LIFE

LABEL_NAMES = ["COMMERCE", "WAY OF LIFE"]


def strip_triggers(text):
    kept = []
    for w in text.split():
        if re.sub(r"[^a-z]", "", w.lower()) not in ALL_TRIGGERS:
            kept.append(w)
    return " ".join(kept)


# Labelling every context (0 = commerce, 1 = way of life, 2 = unlabelled)
seen_contexts = set()
duplicates_dropped = 0
labelled = []
unlabelled_count = 0

for i, occ in enumerate(trade_occurrences):
    tokens = set(re.findall(r"[a-z]+", occ["context"].lower()))
    has_commerce = len(tokens & COMMERCE) > 0
    has_life = len(tokens & WAY_OF_LIFE) > 0

    if has_commerce and not has_life:
        label = 0
    elif has_life and not has_commerce:
        label = 1
    else:
        unlabelled_count += 1
        continue

    # Dropping repeated identical contexts
    if occ["context"] in seen_contexts:
        duplicates_dropped += 1
        continue
    seen_contexts.add(occ["context"])

    labelled.append(
        {
            "occ_index": i,
            "context": occ["context"],
            "stripped": strip_triggers(occ["context"]),
            "label": label,
        }
    )

commerce = [r for r in labelled if r["label"] == 0]
life = [r for r in labelled if r["label"] == 1]

print("Weak labels:")
print(f"  COMMERCE:    {len(commerce)}")
print(f"  WAY OF LIFE: {len(life)}")
print(f"  Unlabelled (both or neither): {unlabelled_count}")
print(f"  Repeated identical contexts dropped: {duplicates_dropped}")

# Balancing the two labels and splitting 80/20
n = min(len(commerce), len(life))
balanced = random.sample(commerce, n) + random.sample(life, n)
random.shuffle(balanced)

split = int(0.8 * len(balanced))
train_data = balanced[:split]
test_data = balanced[split:]

print(f"\nBalanced set: {len(balanced)} ({n} per label)")
print(f"Train size: {len(train_data)}")
print(f"Test size:  {len(test_data)}")


def train_and_evaluate(field, title):
    X_train_texts = [r[field] for r in train_data]
    y_train = [r["label"] for r in train_data]
    X_test_texts = [r[field] for r in test_data]
    y_test = [r["label"] for r in test_data]

    vectorizer = TfidfVectorizer(lowercase=True, min_df=5, max_df=0.9)
    X_train = vectorizer.fit_transform(X_train_texts)
    X_test = vectorizer.transform(X_test_texts)

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1]

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)
    print("Confusion matrix (rows = weak label, columns = prediction):")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification report:")
    print(classification_report(y_test, y_pred, target_names=LABEL_NAMES))
    print(f"ROC AUC: {roc_auc_score(y_test, y_prob):.3f}")

    # Words with the largest weights
    coefs = clf.coef_[0]
    names = vectorizer.get_feature_names_out()
    order = np.argsort(coefs)

    print("\nTop 15 words pushing toward COMMERCE (negative weights):")
    for idx in order[:15]:
        print(f"  {names[idx]:<15} {coefs[idx]:.2f}")

    print("\nTop 15 words pushing toward WAY OF LIFE (positive weights):")
    for idx in order[-15:][::-1]:
        print(f"  {names[idx]:<15} {coefs[idx]:.2f}")

    return vectorizer, clf, y_pred, y_prob


# Version 1: trigger words kept
train_and_evaluate("context", "VERSION 1: trigger words kept")

# Version 2: trigger words removed
vectorizer, clf, y_pred, y_prob = train_and_evaluate(
    "stripped", "VERSION 2: trigger words removed"
)

# Where version 2 fails
print("\n" + "=" * 70)
print("ERRORS OF VERSION 2 (first 10)")
print("=" * 70)
shown = 0
for r, yhat, p in zip(test_data, y_pred, y_prob):
    if r["label"] != yhat:
        print(
            f"\nWeak label: {LABEL_NAMES[r['label']]}, predicted: {LABEL_NAMES[yhat]} (p of way of life = {p:.2f})"
        )
        print(
            f"  [{trade_occurrences[r['occ_index']]['filename']}] ...{r['context']}..."
        )
        shown += 1
        if shown == 10:
            break

# Applying version 2 to every context
all_stripped = [strip_triggers(o["context"]) for o in trade_occurrences]
all_probs = clf.predict_proba(vectorizer.transform(all_stripped))[:, 1]
all_preds = (all_probs >= 0.5).astype(int)

print("\n" + "=" * 70)
print("VERSION 2 APPLIED TO ALL CONTEXTS")
print("=" * 70)
print(f"  Predicted COMMERCE:    {(all_preds == 0).sum()}")
print(f"  Predicted WAY OF LIFE: {(all_preds == 1).sum()}")

# Comparing with the BERT clusters
cross = Counter()
for i in range(len(trade_occurrences)):
    if i in occ_to_cluster:
        cross[(occ_to_cluster[i], int(all_preds[i]))] += 1

print("\nBERT cluster versus classifier prediction:")
print(f"  {'BERT cluster':<15}{'COMMERCE':>12}{'WAY OF LIFE':>14}{'Total':>8}")
for c in range(cluster_data["K"]):
    a = cross[(c, 0)]
    b = cross[(c, 1)]
    print(f"  {'Cluster ' + str(c):<15}{a:>12}{b:>14}{a + b:>8}")

# Most confident and most uncertain predictions
order = np.argsort(all_probs)
print("\nMost confident COMMERCE predictions:")
for idx in order[:3]:
    print(
        f"  ({all_probs[idx]:.2f}) [{trade_occurrences[idx]['filename']}] ...{trade_occurrences[idx]['context']}..."
    )

print("\nMost confident WAY OF LIFE predictions:")
for idx in order[-3:][::-1]:
    print(
        f"  ({all_probs[idx]:.2f}) [{trade_occurrences[idx]['filename']}] ...{trade_occurrences[idx]['context']}..."
    )

print("\nMost uncertain predictions (closest to 0.5):")
uncertain = np.argsort(np.abs(all_probs - 0.5))[:5]
for idx in uncertain:
    print(
        f"  ({all_probs[idx]:.2f}) [{trade_occurrences[idx]['filename']}] ...{trade_occurrences[idx]['context']}..."
    )

# Saving
predictions = [
    {
        "occ_index": i,
        "prob_way_of_life": float(all_probs[i]),
        "prediction": LABEL_NAMES[int(all_preds[i])],
        "bert_cluster": occ_to_cluster.get(i, -1),
    }
    for i in range(len(trade_occurrences))
]
with open(Path("data") / "trade_predictions.json", "w", encoding="utf-8") as f:
    json.dump(predictions, f, indent=2)

print("\nSaved data/trade_predictions.json")
