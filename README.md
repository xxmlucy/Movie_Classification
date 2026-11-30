<div align="center">

# Movie Classification

A k-nearest-neighbors classifier that labels a movie as comedy or thriller from the words in its screenplay

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)
![Course](https://img.shields.io/badge/UC%20Berkeley-Data%208-003262)

<img src="docs/images/word_correlation_more_vs_than.png" alt="Scatter plot with regression line of word frequencies 'more' vs 'than'" width="380">

</div>

## Overview

A from-scratch k-NN genre classifier, built as Project 3 for UC Berkeley's Data 8 (Foundations of Data Science), Fall 2021. The dataset holds 333 movie screenplays from the Cornell Movie-Dialogs Corpus, each described by the relative frequency of 5,000 stemmed words. The notebook explores the data, implements Euclidean distance and k-NN classification with no ML libraries, picks a small set of discriminating words as features, and measures accuracy on a held-out test set.

## Highlights

- Explored word stems (for example, the stem with the most source words is `gener`) and word-to-word correlations with standard units and least-squares regression lines
- Implemented `distance`, `classify`, and `most_common` to build k-NN on top of `datascience` tables
- Hand-picked 10 features from a comedy-vs-thriller word-frequency plot: `killer`, `murder`, `yeah`, `nice`, `great`, `gun`, `love`, `cop`, `kill`, `dead`
- Built a second classifier limited to 5 features and tested it on a separate "friends" dataset

## Results

| Nearest training movies to *Monty Python and the Holy Grail* (2 features) | Comedy share in train vs. test split |
| --- | --- |
| ![k-NN with two features](docs/images/knn_two_feature_neighbors.png) | ![Train/test comedy proportion](docs/images/train_test_comedy_proportion.png) |

From the notebook outputs:

| Classifier | Features | k | Evaluation set | Accuracy |
| --- | --- | --- | --- | --- |
| Main k-NN | 10 hand-picked words | 15 | 50 held-out test movies | **84%** |
| Limited k-NN | 5 words (`audienc`, `bai`, `work`, `outsid`, `clean`) | 15 | friends' movie dataset | 59.5% |

- With only the two features `water` and `feel`, *Monty Python and the Holy Grail* (a comedy) was wrongly classified as a thriller. This motivated better feature selection.
- Most of the main classifier's errors were movies that mix comedy and thriller elements.
- Correlation between the frequencies of "outer" and "space" was r = 0.32.

## Approach

1. **Data:** 333 movies split 283 / 50 into train and test (17/20 for training). Features are word proportions, so each row sums to about 1.
2. **Distance:** Euclidean distance over the selected word-frequency columns.
3. **k-NN:** sort training movies by distance to the test movie, take the `k` closest, and return the majority genre.
4. **Evaluation:** apply the classifier to every test row and compare with the true genres.

## Project Structure

```
.
├── notebooks/
│   └── movie_genre_knn_classifier.ipynb   # full analysis with outputs
├── docs/images/                           # plots extracted from the notebook
├── archive/                               # original placeholder README
└── README.md
```

## Getting Started

The notebook reads course-provided files that are **not included** here: `movies.csv`, `stem.csv`, `friend_movies.csv`, and the image `word_plot.png`. It also imports the course helper module `d8error`. Place them in `notebooks/` next to the notebook. The saved outputs let you read the analysis without them.

```bash
pip install datascience numpy matplotlib jupyter
jupyter notebook notebooks/movie_genre_knn_classifier.ipynb
```

The autograder cells (`otter`, `grader.check(...)`) need the course's test files and can be skipped.

## Tech Stack

Python, Jupyter, `datascience`, NumPy, Matplotlib

## Acknowledgments

Built for **UC Berkeley Data 8: Foundations of Data Science** (Fall 2021). The project skeleton, questions, dataset (derived from the [Cornell Movie-Dialogs Corpus](http://www.cs.cornell.edu/~cristian/Cornell_Movie-Dialogs_Corpus.html)), and autograder tests were provided by the course staff. I wrote the solution code, chose the features, and wrote the answers.
