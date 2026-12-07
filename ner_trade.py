# Named entity recognition on the "trade" contexts

import re
import json
from pathlib import Path
from collections import Counter

import spacy
import matplotlib.pyplot as plt

# Loading the trade contexts
with open(Path("data") / "trade_occurrences.json", "r", encoding="utf-8") as f:
    trade_occurrences = json.load(f)

print(f"Loaded {len(trade_occurrences)} trade contexts.")

# Loading the spaCy English model
nlp = spacy.load("en_core_web_sm")
print("spaCy model loaded.\n")


def normalize_ent(text):
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    return text.lower()


# Running spaCy on every context
all_entities = []
for i, occ in enumerate(trade_occurrences):
    doc = nlp(occ["context"])
    for ent in doc.ents:
        all_entities.append(
            {
                "occ_index": i,
                "filename": occ["filename"],
                "entity_text": ent.text,
                "entity_label": ent.label_,
            }
        )
    if (i + 1) % 1000 == 0:
        print(f"  Processed {i + 1}/{len(trade_occurrences)}...")

print(f"\nTotal entities extracted: {len(all_entities)}")

# Frequency table of entity labels
label_counts = Counter(e["entity_label"] for e in all_entities)
print("\nEntity labels:")
for lab, n in label_counts.most_common():
    print(f"  {lab:<12} {n}")

# Top entities for the labels of interest
KEEP_LABELS = ["GPE", "LOC", "NORP", "ORG", "PERSON"]
counts_by_label = {lab: Counter() for lab in KEEP_LABELS}
for e in all_entities:
    if e["entity_label"] in KEEP_LABELS:
        counts_by_label[e["entity_label"]][normalize_ent(e["entity_text"])] += 1

for lab in KEEP_LABELS:
    print(f"\nTop 15 {lab}:")
    for name, n in counts_by_label[lab].most_common(15):
        print(f"  {n:>6}  {name}")

# Focus entity: places (GPE and LOC together)
place_counts = Counter()
for lab in ["GPE", "LOC"]:
    for name, n in counts_by_label[lab].items():
        place_counts[name] += n

place_occ = set(
    e["occ_index"] for e in all_entities if e["entity_label"] in ["GPE", "LOC"]
)
print(
    f"\nContexts with at least one place: {len(place_occ)} of {len(trade_occurrences)} "
    f"({len(place_occ) / len(trade_occurrences):.1%})"
)

print("\nTop 25 places (GPE + LOC):")
for name, n in place_counts.most_common(25):
    print(f"  {n:>6}  {name}")

# Examples of "trade" next to the most common places
print("\n=== Example contexts: trade next to a place ===")
for name, n in place_counts.most_common(8):
    print(f"\n--- {name} ({n}) ---")
    shown = []
    for e in all_entities:
        if (
            e["entity_label"] in ["GPE", "LOC"]
            and normalize_ent(e["entity_text"]) == name
        ):
            if e["occ_index"] in shown:
                continue
            occ = trade_occurrences[e["occ_index"]]
            print(f"  [{occ['filename']}] ...{occ['context']}...")
            shown.append(e["occ_index"])
            if len(shown) == 2:
                break

# Bar chart of the top 20 places
top20 = place_counts.most_common(20)
names = [name for name, n in top20]
values = [n for name, n in top20]

plt.figure(figsize=(12, 6))
plt.bar(range(len(values)), values)
plt.xticks(range(len(values)), names, rotation=90)
plt.ylabel("Mentions in 'trade' contexts")
plt.title("Top 20 places (GPE + LOC) near 'trade', standard spaCy model")
plt.tight_layout()
plt.savefig("trade_places_top20.png", dpi=150, bbox_inches="tight")
plt.show()

# Saving
with open(Path("data") / "trade_entities.json", "w", encoding="utf-8") as f:
    json.dump(all_entities, f, ensure_ascii=False, indent=2)

counts_out = {lab: dict(c.most_common()) for lab, c in counts_by_label.items()}
with open(Path("data") / "trade_entity_counts.json", "w", encoding="utf-8") as f:
    json.dump(counts_out, f, ensure_ascii=False, indent=2)

print(
    "\nSaved data/trade_entities.json, data/trade_entity_counts.json and trade_places_top20.png"
)
