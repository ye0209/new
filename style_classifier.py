import csv
from functools import lru_cache
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


DATA_PATH = Path(__file__).parent / "data" / "style_samples.csv"
STYLE_ALIASES = {
    "细腻抒情": "细腻克制",
    "简洁冷峻": "紧张冷峻",
    "轻松幽默": "轻快幽默",
}


def load_style_samples() -> tuple[list[str], list[str]]:
    with DATA_PATH.open(encoding="utf-8", newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))

    samples = [
        (
            row["text"].strip(),
            STYLE_ALIASES.get(row["style"].strip(), row["style"].strip()),
        )
        for row in rows
        if row.get("text", "").strip() and row.get("style", "").strip()
    ]
    if not samples or len({style for _, style in samples}) < 2:
        raise ValueError("风格样本为空或类别不足。")
    texts, labels = zip(*samples)
    return list(texts), list(labels)


def _build_pipeline() -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(analyzer="char", ngram_range=(1, 3), min_df=1),
            ),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )


def evaluate_style_classifier() -> dict[str, float | int]:
    texts, labels = load_style_samples()
    train_texts, test_texts, train_labels, test_labels = train_test_split(
        texts,
        labels,
        test_size=0.25,
        random_state=42,
        stratify=labels,
    )
    model = _build_pipeline()
    model.fit(train_texts, train_labels)
    predicted = model.predict(test_texts)
    return {
        "sample_count": len(texts),
        "test_count": len(test_texts),
        "accuracy": float(accuracy_score(test_labels, predicted)),
        "macro_f1": float(f1_score(test_labels, predicted, average="macro")),
    }


@lru_cache(maxsize=1)
def _get_style_model() -> Pipeline:
    texts, labels = load_style_samples()
    model = _build_pipeline()
    model.fit(texts, labels)
    return model


def score_style(text: str) -> dict[str, float]:
    cleaned_text = text.strip()
    if not cleaned_text:
        raise ValueError("章节正文不能为空，无法检测风格。")

    model = _get_style_model()
    probabilities = model.predict_proba([cleaned_text])[0]
    classes = model.named_steps["classifier"].classes_
    return {
        str(style): float(score)
        for style, score in zip(classes, probabilities)
    }


def style_recommendations(
    target_style: str,
    scores: dict[str, float],
) -> list[str]:
    target = STYLE_ALIASES.get(target_style.strip(), target_style.strip())
    if target not in scores:
        return ["可在叙事风格中选择细腻克制、紧张冷峻或轻快幽默后再评估。"]

    predicted = max(scores, key=scores.get)
    recommendations = {
        "细腻克制": "补充少量感官细节和人物内心停顿，压缩解释性对白，避免直接说明情绪。",
        "紧张冷峻": "压缩长句和抒情修饰，增加具体动作、线索以及时间或空间压力。",
        "轻快幽默": "增加自然对话和轻微反差，使用人物反应带出幽默，减少连续沉重的环境渲染。",
    }
    suggestions = [recommendations[target]]

    if predicted != target:
        competing_style_advice = {
            "细腻克制": "当前文字偏感官描写或内心回忆，可按目标风格减少铺陈。",
            "紧张冷峻": "当前文字偏短句和事件推进，可按目标风格补足情绪或环境层次。",
            "轻快幽默": "当前文字偏口语或轻松反差，可按目标风格收敛调侃或增强轻快互动。",
        }
        suggestions.append(
            f"小模型当前最接近“{predicted}”；{competing_style_advice[predicted]}"
        )

    return suggestions
