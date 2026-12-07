# The Meanings of "Trade" in an Early Modern Mercantile Corpus

IDS 570 Text as Data, Term Project (Option A).

This project studies how the meaning of "trade" varies across an early modern mercantile corpus. It uses named entity recognition (spaCy), contextual embeddings (BERT), a logistic regression classifier and close reading. The full report is in `Term Project Report.pdf`.

## Data

The corpus is the course corpus on Canvas (Option A). It is not included in this repository. To run the code, place the `.txt` files in a folder called `texts/` inside the project folder. The place training data for spaCy (`location_train_data.json`) also comes from the course and should be placed in the project folder.

## Setup

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## Running the code

Each script saves its results in `data/`, and later scripts read them, so run them in this order:

| Script | What it does |
| --- | --- |
| `check_duplicates.py` | Finds duplicate and near-duplicate documents with TF-IDF cosine similarity |
| `find_trade.py` | Finds every use of "trade", builds the units of analysis and plots their distribution across documents |
| `ner_trade.py` | Runs the standard spaCy model on the units and counts entities and places |
| `train_spacy_places.py` | Fine-tunes spaCy for place names (GPE and LOC) |
| `ner_trade_tuned.py` | Reruns place recognition with the fine-tuned model and compares it with the standard one |
| `bert_trade_embed.py` | Builds a BERT vector (bert-base-uncased) for each use of "trade" |
| `bert_trade_cluster.py` | Clusters the vectors with K-Means, chooses k with the silhouette score and plots them with PCA |
| `classify_trade.py` | Labels units with trigger words, trains two logistic regression classifiers and applies the second one to all units |

`bert_trade_embed.py` takes a long time on a laptop CPU.

## Figures

- `trade_distribution_top20.png`: the 20 documents with the most units containing "trade"
- `trade_places_top20.png`: the 20 most frequent places, standard spaCy model
- `trade_places_top20_tuned.png`: the 20 most frequent places, fine-tuned model
- `trade_cluster_selection.png`: silhouette score for k = 2 to 7
- `trade_embeddings_pca.png`: PCA projection of the BERT vectors, coloured by cluster
