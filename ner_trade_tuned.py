# Rerunning place recognition with the fine-tuned spaCy model

import re
import json
from pathlib import Path
from collections import Counter

import spacy
import matplotlib.pyplot as plt

# Loading the trade contexts and the standard-model counts
with open(Path("data") / "trade_occurrences.json", "r", encoding="utf-8") as f:
    trade_occurrences = json.load(f)

with open(Path("data") / "trade_entity_counts.json", "r", encoding="utf-8") as f:
    base_counts = json.load(f)

print(f"Loaded {len(trade_occurrences)} trade contexts.")

# Loading the fine-tuned model
nlp = spacy.load(Path("models") / "spacy_loc_tuned")
print("Fine-tuned spaCy model loaded.\n")


def normalize_ent(text):
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    return text.lower()


KEEP_LABELS = ["GPE", "LOC"]

# Running the tuned model on every context
tuned_places = []
for i, occ in enumerate(trade_occurrences):
    doc = nlp(occ["context"])
    for ent in doc.ents:
        if ent.label_ in KEEP_LABELS:
            tuned_places.append(
                {
                    "occ_index": i,
                    "filename": occ["filename"],
                    "entity_text": ent.text,
                    "entity_label": ent.label_,
                }
            )
    if (i + 1) % 1000 == 0:
        print(f"  Processed {i + 1}/{len(trade_occurrences)}...")

# Counting by label
counts_by_label = {lab: Counter() for lab in KEEP_LABELS}
for m in tuned_places:
    counts_by_label[m["entity_label"]][normalize_ent(m["entity_text"])] += 1

for lab in KEEP_LABELS:
    print(f"\nTop 15 {lab} (tuned):")
    for name, n in counts_by_label[lab].most_common(15):
        print(f"  {n:>6}  {name}")

# Merging GPE and LOC for both models
tuned_counts = Counter()
base_merged = Counter()
for lab in KEEP_LABELS:
    for name, n in counts_by_label[lab].items():
        tuned_counts[name] += n
    for name, n in base_counts[lab].items():
        base_merged[name] += n

print(f"\nTotal place mentions (standard): {sum(base_merged.values())}")
print(f"Total place mentions (tuned):    {sum(tuned_counts.values())}")

place_occ = set(m["occ_index"] for m in tuned_places)
print(
    f"Contexts with at least one place (tuned): {len(place_occ)} of {len(trade_occurrences)} "
    f"({len(place_occ) / len(trade_occurrences):.1%})"
)

print("\nTop 25 places (tuned):")
for name, n in tuned_counts.most_common(25):
    print(f"  {n:>6}  {name}")

# Comparing standard and tuned counts
all_places = set(base_merged) | set(tuned_counts)
diff = {
    place: tuned_counts.get(place, 0) - base_merged.get(place, 0)
    for place in all_places
}

print("\nBiggest increases (tuned minus standard):")
for place, delta in sorted(diff.items(), key=lambda x: -x[1])[:15]:
    print(f"  {delta:>6}  {place}")

print("\nBiggest decreases (tuned minus standard):")
for place, delta in sorted(diff.items(), key=lambda x: x[1])[:15]:
    print(f"  {delta:>6}  {place}")

# Examples of "trade" next to the most common places
print("\n=== Example contexts: trade next to a place (tuned) ===")
for name, n in tuned_counts.most_common(8):
    print(f"\n--- {name} ({n}) ---")
    shown = []
    for m in tuned_places:
        if normalize_ent(m["entity_text"]) == name:
            if m["occ_index"] in shown:
                continue
            occ = trade_occurrences[m["occ_index"]]
            print(f"  [{occ['filename']}] ...{occ['context']}...")
            shown.append(m["occ_index"])
            if len(shown) == 2:
                break

# Bar chart of the top 20 places
top20 = tuned_counts.most_common(20)
names = [name for name, n in top20]
values = [n for name, n in top20]

plt.figure(figsize=(12, 6))
plt.bar(range(len(values)), values)
plt.xticks(range(len(values)), names, rotation=90)
plt.ylabel("Mentions in 'trade' contexts")
plt.title("Top 20 places (GPE + LOC) near 'trade', fine-tuned spaCy model")
plt.tight_layout()
plt.savefig("trade_places_top20_tuned.png", dpi=150, bbox_inches="tight")
plt.show()

# Saving
with open(Path("data") / "trade_places_tuned.json", "w", encoding="utf-8") as f:
    json.dump(tuned_places, f, ensure_ascii=False, indent=2)

counts_out = {lab: dict(c.most_common()) for lab, c in counts_by_label.items()}
with open(Path("data") / "trade_place_counts_tuned.json", "w", encoding="utf-8") as f:
    json.dump(counts_out, f, ensure_ascii=False, indent=2)

print(
    "\nSaved data/trade_places_tuned.json, data/trade_place_counts_tuned.json "
    "and trade_places_top20_tuned.png"
)
