# Fake News Detection (NLP)

A text-classification project that labels news articles as fake or true using TF-IDF features and machine learning.

Author: Abdallah Sayed

## What is in this repo

- `proj.ipynb`: notebook covering the full workflow
  - loads `Fake.csv` and `True.csv` and labels them (0 = fake, 1 = true)
  - removes duplicate rows and checks the label distribution
  - cleans text (lowercase, remove non-letters, remove English stop words, lemmatize) with NLTK
  - stratified 80/20 train/test split
  - TF-IDF features (5,000 max features)
  - compares Logistic Regression and Linear SVM on accuracy, F1 and recall
- `app.py`: Streamlit app that trains a TF-IDF (unigrams and bigrams) + Logistic Regression pipeline on the datasets and classifies a headline and article text you enter. It also shows test accuracy and F1 for the split it trains on.
- `requirements.txt`: Python dependencies for the app.

## Dataset

The datasets are not included in this repo. The code expects two CSV files, `Fake.csv` and `True.csv`, each with `title`, `text`, `subject` and `date` columns. Place them next to `app.py` and the notebook.

## Run the app

```bash
pip install -r requirements.txt
streamlit run app.py
```

To run the notebook, also install `numpy`, `matplotlib`, `seaborn` and `nltk`.

## Note

The model finds patterns in its training data. Its prediction is not a fact-check.

## Tech

Python, Pandas, NLTK, scikit-learn, Streamlit
