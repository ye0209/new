import csv
from functools import lru_cache
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


DATA_PATH = Path(__file__).parent / "data" / "genre_samples.csv"


def load_samples() -> tuple[list[str], list[str]]:
    with DATA_PATH.open(encoding="utf-8", newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))

    texts = [row["text"].strip() for row in rows if row.get("text", "").strip()]
    labels = [row["genre"].strip() for row in rows if row.get("text", "").strip()]
    if len(texts) != len(labels) or not texts:
        raise ValueError("题材训练数据为空或格式不正确。")
    if len(set(labels)) < 2:
        raise ValueError("题材训练数据至少需要两个类别。")
    return texts, labels


def _build_pipeline() -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(analyzer="char", ngram_range=(1, 3), min_df=1),
            ),
            ("classifier", LinearSVC(class_weight="balanced", random_state=42)),
        ]
    )


def evaluate_classifier() -> dict[str, float | int]:
    texts, labels = load_samples()
    train_texts, test_texts, train_labels, test_labels = train_test_split(
        texts,
        labels,
        test_size=0.25,
        random_state=42,
        stratify=labels,
    )
    evaluation_model = _build_pipeline()
    evaluation_model.fit(train_texts, train_labels)
    predictions = evaluation_model.predict(test_texts)
    return {
        "sample_count": len(texts),
        "test_count": len(test_texts),
        "accuracy": float(accuracy_score(test_labels, predictions)),
        "macro_f1": float(f1_score(test_labels, predictions, average="macro")),
    }


@lru_cache(maxsize=1)
def _get_trained_classifier() -> Pipeline:
    texts, labels = load_samples()
    classifier = _build_pipeline()
    classifier.fit(texts, labels)
    return classifier


def available_genres() -> list[str]:
    _, labels = load_samples()
    return list(dict.fromkeys(labels))


def predict_genre(text: str) -> str:
    cleaned_text = text.strip()
    if not cleaned_text:
        raise ValueError("请先输入灵感文本再识别题材。")
    return str(_get_trained_classifier().predict([cleaned_text])[0])
