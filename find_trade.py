# Finding every occurrence of "trade" in the corpus

import re
import json
import random
from pathlib import Path
from collections import Counter

import numpy as np
import matplotlib.pyplot as plt

# Loading all the text files in my "texts" directory
TEXT_DIR = Path("texts")
documents = []
for path in sorted(TEXT_DIR.glob("*.txt")):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read().strip()
    if len(text) > 50:
        documents.append({"filename": path.name, "text": text})

print(f"Loaded {len(documents)} documents.\n")

# Search pattern for "trade" and its word forms
trade_pattern = re.compile(r"\b(trade|trades|traded|trading)\b", re.IGNORECASE)

trade_occurrences = []
total_hits = 0

for i, doc in enumerate(documents):
    sentences = re.split(r"[.;!?]+", doc["text"])

    # Lining up all words of the document and noting where each sentence starts
    doc_words = []
    sentence_starts = []
    for sent in sentences:
        sentence_starts.append(len(doc_words))
        doc_words.extend(sent.split())

    for s, sent in enumerate(sentences):
        words = sent.split()
        if len(words) < 5:
            continue

        matches = trade_pattern.findall(sent)
        if matches:
            total_hits += len(matches)

            # Keeping 30 words on each side of the first "trade", across sentence ends
            position = 0
            for j, w in enumerate(words):
                if trade_pattern.search(w):
                    position = j
                    break
            center = sentence_starts[s] + position
            context = " ".join(doc_words[max(0, center - 30) : center + 31])

            trade_occurrences.append(
                {
                    "doc_index": i,
                    "filename": doc["filename"],
                    "sentence": sent.strip(),
                    "context": context,
                    "match": matches[0].lower(),
                    "position_in_sentence": position,
                    "sentence_length": len(words),
                }
            )

# Finding total number of occurrences
unique_docs = len(set(o["doc_index"] for o in trade_occurrences))
print(f"Total uses of 'trade' (all word forms): {total_hits}")
print(
    f"Sentences that contain 'trade' (our unit of analysis): {len(trade_occurrences)}"
)
print(f"Documents that contain 'trade': {unique_docs} out of {len(documents)}\n")

# Finding which word forms appear, and how often
form_counts = Counter(o["match"] for o in trade_occurrences)
print("Word forms (first match in each sentence):")
for form, n in form_counts.most_common():
    print(f"  {form:<10} {n}")

# Finding distribution across documents
doc_counts = Counter(o["filename"] for o in trade_occurrences)
counts_list = list(doc_counts.values())

print("\nDistribution across documents (sentences per document):")
print(f"  Mean:   {np.mean(counts_list):.1f}")
print(f"  Median: {np.median(counts_list):.1f}")
print(f"  Max:    {max(counts_list)}")
print(
    f"  Documents with only 1 or 2 sentences: {sum(1 for n in counts_list if n <= 2)}"
)

print("\nTop 15 documents by number of 'trade' sentences:")
for fn, n in doc_counts.most_common(15):
    print(f"  {fn:<35} {n}")

# Checks: sentence length and where "trade" sits
sentence_lengths = [o["sentence_length"] for o in trade_occurrences]
context_lengths = [len(o["context"].split()) for o in trade_occurrences]
long_words = sum(n for n in sentence_lengths if n > 300)
far_in = sum(1 for o in trade_occurrences if o["position_in_sentence"] >= 390)
ends_sentence = sum(
    1
    for o in trade_occurrences
    if o["position_in_sentence"] == o["sentence_length"] - 1
)

print("\n=== Checks ===")
print("\nSentence length (words):")
print(f"  Median: {np.median(sentence_lengths):.0f}")
print(f"  Max:    {max(sentence_lengths)}")
print(
    f"  Sentences longer than 300 words: {sum(1 for n in sentence_lengths if n > 300)}"
)
print(
    f"  Share of all words that sit in those long sentences: {long_words / sum(sentence_lengths):.1%}"
)
print(
    f"  'trade' at word 390 or later in its sentence (past BERT's 512-token limit): {far_in}"
)
print(
    f"  'trade' is the last word of its sentence: {ends_sentence} "
    f"({ends_sentence / len(trade_occurrences):.1%})"
)

print("\nContext length after the 30-word window (words):")
print(f"  Median: {np.median(context_lengths):.0f}")
print(f"  Max:    {max(context_lengths)}")

# Shows 10 random examples with "trade" in context
random.seed(42)
print("\n=== 10 random 'trade' contexts ===\n")
for occ in random.sample(trade_occurrences, 10):
    print(f"[{occ['filename']}]")
    print(f"  ...{occ['context']}...\n")

# Bar chart of the top 20 documents
top20 = doc_counts.most_common(20)
names = [fn.replace(".txt", "") for fn, n in top20]
values = [n for fn, n in top20]

plt.figure(figsize=(12, 6))
plt.bar(range(len(values)), values)
plt.xticks(range(len(values)), names, rotation=90)
plt.ylabel("Sentences containing 'trade'")
plt.title("Top 20 documents by number of 'trade' sentences")
plt.tight_layout()
plt.savefig("trade_distribution_top20.png", dpi=150, bbox_inches="tight")
plt.show()

# Saving
Path("data").mkdir(exist_ok=True)
with open(Path("data") / "trade_occurrences.json", "w", encoding="utf-8") as f:
    json.dump(trade_occurrences, f, ensure_ascii=False, indent=2)

with open(Path("data") / "trade_doc_counts.json", "w", encoding="utf-8") as f:
    json.dump(dict(doc_counts.most_common()), f, indent=2)

print(
    "\nSaved data/trade_occurrences.json, data/trade_doc_counts.json and trade_distribution_top20.png"
)
