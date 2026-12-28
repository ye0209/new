import csv
from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score

from genre_classifier import predict_genre


SAMPLES_PATH = Path(__file__).parent / "data" / "genre_samples_public_domain.csv"


def main() -> None:
    with SAMPLES_PATH.open(encoding="utf-8", newline="") as csv_file:
        samples = list(csv.DictReader(csv_file))

    if not samples:
        raise ValueError("外部作品样本文件为空。")

    expected = [sample["genre"].strip() for sample in samples]
    predicted = [predict_genre(sample["text"]) for sample in samples]
    print(f"samples={len(samples)}")
    print(f"accuracy={accuracy_score(expected, predicted):.3f}")
    print(f"macro_f1={f1_score(expected, predicted, average='macro', zero_division=0):.3f}")
    for sample, prediction in zip(samples, predicted):
        print(
            f"{sample['source_title']}: "
            f"gold={sample['genre']}, predicted={prediction}"
        )


if __name__ == "__main__":
    main()
