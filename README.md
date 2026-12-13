# News Category Classifier

Classic machine learning project for classifying English news articles into 12 categories, using TF-IDF features with Logistic Regression and LinearSVC.

## Overview

The model receives a news headline together with its short description and predicts the category of the article (for example `POLITICS`, `SPORTS`, `TECH`).

- **Dataset:** [News Category Dataset v3](https://www.kaggle.com/datasets/rmisra/news-category-dataset) (HuffPost articles)
- **Categories (12):** BUSINESS, CRIME, ENTERTAINMENT, FOOD & DRINK, HEALTHY LIVING, PARENTING, POLITICS, SCIENCE, SPORTS, STYLE & BEAUTY, TECH, TRAVEL
- **Input text:** `headline + short_description`
- **Features:** TF-IDF (unigrams and bigrams, 50,000 features)
- **Models:** Logistic Regression, LinearSVC (both tuned with `GridSearchCV`), Multinomial Naive Bayes as a baseline

## Pipeline

1. **EDA and preprocessing** (`notebooks/01_eda.ipynb`): remove duplicates, select 12 categories, sample 50% of each category, stratified 80/20 train/test split, TF-IDF vectorization.
2. **Modeling** (`notebooks/02_models.ipynb`): hyperparameter tuning with 3-fold cross-validation and evaluation on the test set.
3. **Prediction** (`notebooks/03_prediction.ipynb` and `src/03_predict.py`): load the saved vectorizer and models, then classify a new text.

## Results

Evaluated on the held-out test set (11,344 samples):

| Model | Accuracy | Macro F1 |
|---|---|---|
| Logistic Regression | 0.80 | 0.73 |
| LinearSVC (C=0.5, max_iter=500) | 0.81 | 0.74 |
| Multinomial Naive Bayes (baseline) | 0.64 | 0.41 |

The dataset is imbalanced (POLITICS is about 31% of the samples), so macro F1 is the more honest metric. Small classes such as TECH and SCIENCE have the lowest recall.

## Project structure

```
news-category-classifier/
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_models.ipynb
│   └── 03_prediction.ipynb
├── src/
│   └── 03_predict.py
├── data/       # not tracked, put the dataset here
├── models/     # saved vectorizer and models
├── requirements.txt
└── README.md
```

## How to run

```bash
pip install -r requirements.txt
```

1. Download `News_Category_Dataset_v3.json` from Kaggle and place it in `data/`.
2. Run `notebooks/01_eda.ipynb`, then `notebooks/02_models.ipynb`. This creates the files in `models/`.
3. Predict from the terminal:

```bash
python src/03_predict.py
```

Then type a news headline, for example:

```
Zelensky says Russia hit Ukrainian power plant 'immediately after' Trump declared energy ceasefire
logistic_regression predict : ['POLITICS']
linear_svc predict : ['POLITICS']
```

> Models are saved with `joblib`, so use the same scikit-learn version listed in `requirements.txt` when loading them.

## Limitations

- The dataset covers HuffPost articles from 2012 to 2022, so performance on other sources or newer news may be lower.
- Some categories overlap heavily (for example HEALTHY LIVING and PARENTING), which limits accuracy for any bag-of-words model.
- Class imbalance is not handled explicitly (no class weights or resampling).
