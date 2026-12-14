"""Rebuild the published summaries with Python 3.9+ and the standard library."""
import csv
import math
from collections import Counter, defaultdict
from itertools import combinations, product
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
MODELS = ("0.6b-base", "0.6b-lora", "4b-base", "4b-lora")
RATERS = {f"R{i:02}" for i in range(1, 11)}


def read(name):
    with (ROOT / "data" / name).open(encoding="utf-8-sig", newline="") as source:
        yield from csv.DictReader(source)


def write(name, header, rows):
    with (ROOT / "results" / name).open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.writer(target, lineterminator="\n")
        writer.writerow(header.split())
        writer.writerows(rows)


def slot(row):
    return row["question_id"], row["model_name"], int(row["rank"])


def ordinal_alpha(items):
    # Category midranks depend on the marginal frequencies in this subset.
    counts = Counter(score for item in items for score in item)
    positions = [sum(counts[j] for j in range(i)) + counts[i] / 2 for i in range(3)]
    total = sum(counts.values())
    observed = sum(
        (positions[a] - positions[b]) ** 2
        for item in items for a, b in combinations(item, 2)
    ) / (len(items) * math.comb(len(RATERS), 2))
    expected = sum(
        counts[a] * counts[b] * (positions[a] - positions[b]) ** 2
        for a, b in combinations(range(3), 2)
    ) / math.comb(total, 2)
    return 1 - observed / expected


def dcg(scores):
    return sum(value / math.log2(rank + 1) for rank, value in enumerate(scores[:10], 1))


def metrics(scores, ideal):
    first = next((i for i, value in enumerate(scores, 1) if value >= 1), None)
    return (mean(scores), int(scores[0] >= 1), dcg(scores) / ideal if ideal else 0,
            1 / first if first else 0, mean(value < 1 for value in scores))


def main():
    questions = list(read("questions.csv"))
    types = {row["question_id"]: row["question_type"] for row in questions}
    if len(questions) != 50 or sorted(Counter(types.values()).values()) != [10] * 5:
        raise ValueError("Expected five categories of ten distinct questions")
    results = list(read("retrieval_results.csv"))
    docs = {slot(row): row for row in results}
    expected = set(product(types, MODELS, range(1, 21)))
    if len(results) != len(expected) or docs.keys() != expected:
        raise ValueError("Missing or duplicate retrieval slots")

    ratings = defaultdict(dict)
    repeats = defaultdict(list)
    chunks = defaultdict(lambda: defaultdict(list))
    for row in read("expert_ratings.csv"):
        key = slot(row)
        rater, value = row["rater_id"], int(row["rating"])
        if rater in ratings[key] or rater not in RATERS or value not in (0, 1, 2):
            raise ValueError(f"Invalid or duplicate rating at {key}")
        ratings[key][rater] = value
        repeats[rater, key[0], docs[key]["article_id"]].append(value)
        chunks[key[0], docs[key]["chunk_id"]][rater].append(value)
    if any(ratings[key].keys() != RATERS for key in expected):
        raise ValueError("Every slot requires exactly ten ratings")

    gains = {key: mean(values.values()) for key, values in ratings.items()}
    pool = defaultdict(list)
    for (question, chunk), by_rater in chunks.items():
        pool[question].append(mean(mean(values) for values in by_rater.values()))
    by_question = []
    by_model = defaultdict(list)
    for question in sorted(types):
        ideal = dcg(sorted(pool[question], reverse=True))
        for model in MODELS:
            values = [gains[question, model, rank] for rank in range(1, 21)]
            measures = metrics(values, ideal)
            by_question.append((question, model, *measures))
            by_model[model].append(measures)

    agreement = []
    for category in ["overall", *sorted(set(types.values()))]:
        items = [list(values.values()) for key, values in ratings.items()
                 if category == "overall" or types[key[0]] == category]
        agreement.append((category, len(items), ordinal_alpha(items)))
    ranges = Counter(max(v) - min(v) for v in repeats.values() if len(v) > 1)
    (ROOT / "results").mkdir(exist_ok=True)
    columns = "model_name mean_relevance p1 ndcg10 mrr20 below1"
    write("mean_ratings.csv", "question_id model_name rank mean_rating",
          [(*key, gains[key]) for key in sorted(gains)])
    write("by_question.csv", "question_id " + columns, by_question)
    write("retrieval_metrics.csv", columns,
          [(model, *map(mean, zip(*by_model[model]))) for model in MODELS])
    write("inter_rater_agreement.csv", "question_type items ordinal_alpha", agreement)
    write("repeated_ratings.csv", "score_range groups", [(i, ranges[i]) for i in range(3)])
    print(f"Verified {len(gains)} slots and {len(gains) * len(RATERS)} ratings.")


if __name__ == "__main__":
    main()
