from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline


DATA_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="wide",
)


@st.cache_data
def load_data():
    fake_path = DATA_DIR / "Fake.csv"
    true_path = DATA_DIR / "True.csv"
    missing = [path.name for path in (fake_path, true_path) if not path.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing dataset file(s): {', '.join(missing)}. "
            "Place Fake.csv and True.csv next to app.py."
        )

    fake = pd.read_csv(fake_path)
    true = pd.read_csv(true_path)
    fake["label"] = 0
    true["label"] = 1
    data = pd.concat([fake, true], ignore_index=True)
    data["title"] = data["title"].fillna("").astype(str)
    data["text"] = data["text"].fillna("").astype(str)
    data["content"] = data["title"] + " " + data["text"]
    return data.drop_duplicates(subset=["content", "label"]).reset_index(drop=True)


@st.cache_resource
def train_model():
    data = load_data()
    x_train, x_test, y_train, y_test = train_test_split(
        data["content"],
        data["label"],
        test_size=0.2,
        random_state=42,
        stratify=data["label"],
    )
    model = make_pipeline(
        TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            stop_words="english",
        ),
        LogisticRegression(max_iter=1000),
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    return (
        model,
        accuracy_score(y_test, predictions),
        f1_score(y_test, predictions),
    )


st.title("📰 Fake News Detector")
st.caption(
    "A text-classification demo trained on the project's Fake and True news datasets."
)
st.info(
    "This model identifies patterns in its training data; its prediction is not "
    "a fact-check. Verify important claims with reliable sources."
)

try:
    data = load_data()
    model, accuracy, f1 = train_model()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

fake_count = int((data["label"] == 0).sum())
true_count = int((data["label"] == 1).sum())

metric_columns = st.columns(3)
metric_columns[0].metric("Articles", f"{len(data):,}")
metric_columns[1].metric("Test accuracy", f"{accuracy:.1%}")
metric_columns[2].metric("Test F1 score", f"{f1:.1%}")

with st.sidebar:
    st.header("Dataset")
    st.write(f"Fake articles: **{fake_count:,}**")
    st.write(f"True articles: **{true_count:,}**")
    st.caption("Labels follow the source CSV files.")

st.subheader("Classify an article")
with st.form("article_form"):
    title = st.text_input("Headline")
    article = st.text_area("Article text", height=220)
    submitted = st.form_submit_button("Analyze article", type="primary")

if submitted:
    content = f"{title.strip()} {article.strip()}".strip()
    if not content:
        st.warning("Enter a headline or article text first.")
    else:
        prediction = int(model.predict([content])[0])
        probabilities = model.predict_proba([content])[0]
        label = "True" if prediction == 1 else "Fake"
        confidence = float(probabilities[prediction])
        if prediction == 1:
            st.success(f"Model prediction: **{label} news**")
        else:
            st.warning(f"Model prediction: **{label} news**")
        st.write(f"Model score for this prediction: **{confidence:.1%}**")
