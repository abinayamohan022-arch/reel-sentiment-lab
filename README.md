# Reel Sentiment Lab

A five-star sentiment classifier for short movie review phrases, built from scratch — no ML libraries. A softmax regression model is trained on hand-rolled text features (Bag-of-Words and N-Grams, plus TF–IDF-weighted extensions of each) and compared side by side.

The project has two parts:

1. **Python pipeline** — the original from-scratch implementation: data loading, feature extraction, and softmax regression trained with batch or stochastic gradient descent.
2. **Website** (`reel_sentiment_lab.html`) — a single self-contained HTML file that reimplements the same pipeline in JavaScript and runs entirely in the browser. No server, no build step. Open the file and it works.

## Live in the browser

Open `reel_sentiment_lab.html` in any browser. Three screens:

- **Overview** — explains the pipeline and the four feature methods
- **The Lab** — trains all four models on a bundled 125-phrase sample set and compares loss curves and accuracy
- **Predictor** — rate your own review text from 1 to 5 stars, with a probability breakdown and a visualization of which vocabulary words were used

## Feature methods

| Method | Description |
|---|---|
| Bag-of-Words | Raw word counts over a fixed vocabulary |
| Weighted Bag-of-Words *(extended)* | Bag-of-Words counts reweighted by TF–IDF, with rare-term pruning |
| N-Gram | Binary presence of unigrams + bigrams |
| Weighted N-Gram *(extended)* | N-Gram features reweighted by TF–IDF, with rare-term pruning |

## Python pipeline

```
data_preprocess.py       # loads a tab-separated dataset (Phrase, Sentiment columns)
feature_extraction.py    # BagOfWord and NGram vectorizers
softmax_regerssion.py    # SoftmaxRegression: fit (batch/stochastic), predict, score
main.py                  # trains BoW and N-Gram models, plots loss curves, prints accuracy
```

### Requirements

```
pip install numpy pandas matplotlib scikit-learn
```

### Run

Place a tab-separated dataset (e.g. the Kaggle "Movie Review Sentiment Analysis" `train.tsv`, with `Phrase` and `Sentiment` columns) at `../dataset/kaggle-movie-review/train.tsv` relative to the scripts, or update the path in `data_preprocess.py`. Then:

```
python main.py
```

This trains a softmax regression model on Bag-of-Words features and another on N-Gram features, prints train/test accuracy for each, and plots their loss curves.

## Project structure

```
reel-sentiment-lab/
├── reel_sentiment_lab.html   # the website — open directly in a browser
├── main.py
├── data_preprocess.py
├── feature_extraction.py
├── softmax_regerssion.py
└── README.md
```

## Notes

- The sample data used by the website is synthetic (written for this project), not real critic reviews, so it works out of the box without any dataset file.
- The website's models are small and train in well under a second in-browser; results on the bundled sample are illustrative, not a benchmark.
