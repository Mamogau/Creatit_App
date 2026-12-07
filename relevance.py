import csv
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split

LABEL_FIELDS = ("topic", "title", "snippet", "url", "relevant")
MIN_LABELS_PER_CLASS = 4


def label_file() -> Path:
    path = Path(os.getenv("RELEVANCE_DATA", "feedback/relevance.csv"))
    return path if path.is_absolute() else Path(__file__).parent / path


def load_examples(path: Path | None = None) -> list[dict[str, str]]:
    data_path = path or label_file()
    if not data_path.exists():
        return []
    with data_path.open("r", newline="", encoding="utf-8") as file:
        return [
            row for row in csv.DictReader(file) if row.get("relevant", "") in {"0", "1"}
        ]


def save_label(
    topic: str, source: dict[str, Any], relevant: bool, path: Path | None = None
) -> None:
    data_path = path or label_file()
    data_path.parent.mkdir(parents=True, exist_ok=True)
    rows = load_examples(data_path)
    row = {
        "topic": topic,
        "title": str(source.get("title", "")),
        "snippet": str(source.get("body", "")),
        "url": str(source.get("href", "")),
        "relevant": str(int(relevant)),
    }
    key = (topic.casefold(), row["url"])
    rows = [
        old
        for old in rows
        if (old.get("topic", "").casefold(), old.get("url", "")) != key
    ]
    rows.append(row)
    with data_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=LABEL_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _texts(example: dict[str, Any]) -> tuple[str, str, str]:
    return (
        str(example.get("topic", "")),
        str(example.get("title", "")),
        str(example.get("snippet", example.get("body", ""))),
    )


def _pair_features(
    examples: list[dict[str, Any]],
    word_vectorizer: TfidfVectorizer,
    char_vectorizer: TfidfVectorizer,
    fit: bool,
) -> np.ndarray:
    segments = [_texts(example) for example in examples]
    all_text = [text for row in segments for text in row]
    if fit:
        word_vectorizer.fit(all_text)
        char_vectorizer.fit(all_text)
    word_vectors = word_vectorizer.transform(all_text)
    char_vectors = char_vectorizer.transform(all_text)

    def similarities(vectors: Any) -> np.ndarray:
        topics = vectors[0::3]
        titles = vectors[1::3]
        snippets = vectors[2::3]
        documents = [f"{title} {snippet}".strip() for _, title, snippet in segments]
        document_vectors = (
            word_vectorizer.transform(documents)
            if vectors is word_vectors
            else char_vectorizer.transform(documents)
        )
        topic_document = vectors[0::3]
        return np.column_stack(
            [
                np.asarray(topics.multiply(titles).sum(axis=1)).ravel(),
                np.asarray(topics.multiply(snippets).sum(axis=1)).ravel(),
                np.asarray(
                    topic_document.multiply(document_vectors).sum(axis=1)
                ).ravel(),
            ]
        )

    word_features = similarities(word_vectors)
    char_features = similarities(char_vectors)
    overlaps = []
    for topic, title, snippet in segments:
        topic_terms = set(re.findall(r"\b[\w'-]+\b", topic.casefold()))
        source_terms = set(re.findall(r"\b[\w'-]+\b", f"{title} {snippet}".casefold()))
        overlaps.append(len(topic_terms & source_terms) / max(len(topic_terms), 1))
    return np.column_stack([word_features, char_features, overlaps])


def _new_vectorizers() -> tuple[TfidfVectorizer, TfidfVectorizer]:
    return (
        TfidfVectorizer(stop_words="english", ngram_range=(1, 2)),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=50000),
    )


def _has_training_data(examples: list[dict[str, str]]) -> bool:
    counts = Counter(row["relevant"] for row in examples)
    return all(counts[label] >= MIN_LABELS_PER_CLASS for label in ("0", "1"))


def rank_sources(
    topic: str,
    sources: list[dict[str, Any]],
    path: Path | None = None,
) -> list[dict[str, Any]]:
    examples = load_examples(path)
    documents = [
        {
            "topic": topic,
            "title": str(source.get("title", "")),
            "snippet": str(source.get("body", "")),
        }
        for source in sources
    ]
    if _has_training_data(examples):
        word_vectorizer, char_vectorizer = _new_vectorizers()
        train_features = _pair_features(
            examples, word_vectorizer, char_vectorizer, True
        )
        model = LogisticRegression(class_weight="balanced", max_iter=1000)
        model.fit(train_features, [int(row["relevant"]) for row in examples])
        scores = model.predict_proba(
            _pair_features(documents, word_vectorizer, char_vectorizer, False)
        )[:, 1]
        ranker = "logistic-regression"
    else:
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        try:
            vectors = vectorizer.fit_transform(
                [topic]
                + [f"{source['title']} {source['snippet']}" for source in documents]
            )
            scores = cosine_similarity(vectors[0:1], vectors[1:]).flatten()
        except ValueError:
            scores = np.zeros(len(sources))
        ranker = "tfidf-baseline"

    ranked = [
        {**source, "relevance": float(score), "ranker": ranker}
        for source, score in zip(sources, scores)
    ]
    return sorted(ranked, key=lambda source: source["relevance"], reverse=True)


def _metrics(expected: list[int], predicted: list[int]) -> dict[str, float]:
    return {
        "precision": precision_score(expected, predicted, zero_division=0),
        "recall": recall_score(expected, predicted, zero_division=0),
        "f1": f1_score(expected, predicted, zero_division=0),
    }


def evaluate_rankers(path: Path | None = None) -> dict[str, Any]:
    examples = load_examples(path)
    if not _has_training_data(examples):
        raise ValueError(
            "Evaluation needs at least four relevant and four irrelevant labels. "
            f"Found {len(examples)} total labels."
        )

    labels = [int(row["relevant"]) for row in examples]
    train_rows, test_rows, train_labels, test_labels = train_test_split(
        examples,
        labels,
        test_size=0.25,
        random_state=42,
        stratify=labels,
    )
    word_vectorizer, char_vectorizer = _new_vectorizers()
    train_features = _pair_features(train_rows, word_vectorizer, char_vectorizer, True)
    test_features = _pair_features(test_rows, word_vectorizer, char_vectorizer, False)
    model = LogisticRegression(class_weight="balanced", max_iter=1000)
    model.fit(train_features, train_labels)
    supervised_predictions = model.predict(test_features).tolist()

    baseline_train_scores = train_features[:, 2]
    baseline_test_scores = test_features[:, 2]
    thresholds = np.unique(baseline_train_scores)
    threshold = max(
        thresholds,
        key=lambda value: f1_score(
            train_labels, (baseline_train_scores >= value).astype(int), zero_division=0
        ),
    )
    baseline_predictions = (baseline_test_scores >= threshold).astype(int).tolist()
    return {
        "labeled_examples": len(examples),
        "train_examples": len(train_rows),
        "test_examples": len(test_rows),
        "tfidf_baseline": _metrics(test_labels, baseline_predictions),
        "logistic_regression": _metrics(test_labels, supervised_predictions),
        "baseline_threshold": float(threshold),
    }
