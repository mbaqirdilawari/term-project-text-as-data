# Checking the corpus for duplicate documents

from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Loading every text file, including the ones set aside
documents = []
for folder in ["texts", "excluded_files"]:
    for path in sorted(Path(folder).glob("*.txt")):
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read().strip()
        documents.append({"folder": folder, "filename": path.name, "text": text})

print(f"Loaded {len(documents)} documents from texts/ and excluded_files/\n")

# TF-IDF vectors, ignoring words found in more than half of all documents
vectorizer = TfidfVectorizer(lowercase=True, min_df=2, max_df=0.5, max_features=20000)
tfidf = vectorizer.fit_transform([d["text"] for d in documents])
sim = cosine_similarity(tfidf)

THRESHOLD = 0.90
pairs = []
for i in range(len(documents)):
    for j in range(i + 1, len(documents)):
        if sim[i][j] >= THRESHOLD:
            pairs.append((sim[i][j], i, j))

pairs.sort(reverse=True)

print(
    f"Pairs of documents with cosine similarity of {THRESHOLD} or more: {len(pairs)}\n"
)
for score, i, j in pairs:
    a = documents[i]
    b = documents[j]
    print(
        f"  {score:.3f}  {a['folder']}/{a['filename']}  <->  {b['folder']}/{b['filename']}"
    )
