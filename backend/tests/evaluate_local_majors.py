"""Manual Ollama smoke test on two synthetic prompts per pilot discipline."""
import csv
from pathlib import Path

from agents.major_discovery.local import prepare, rank
from agents.major_discovery.tools.embeddings import QUERY_PREFIX, generate_embeddings
from agents.majors import MAJORS

CASES = {
    "11.0701": ["I want to create mobile apps for my classmates.", "I like writing code to build video games."],
    "30.7001": ["I use statistics to predict basketball results.", "I want to find hidden trends in huge datasets."],
    "14.1001": ["I like soldering circuit boards for radios.", "I want to build sensors for robots."],
    "14.1901": ["I enjoy taking apart engines and studying gears.", "I use CAD to design parts for machines."],
    "52.0201": ["I want to run a startup and manage employees.", "I enjoy marketing products and managing budgets."],
    "45.0601": ["How do interest rates affect inflation?", "I wonder how taxes influence consumer choices."],
    "26.0101": ["I like studying cells and DNA.", "I love observing animals and ecosystems."],
    "42.0101": ["I want to know why people form habits.", "How do emotions affect our memories?"],
    "27.0101": ["I love proving theorems about prime numbers.", "I like abstract algebra and geometry puzzles."],
    "45.1001": ["I follow elections and debates about government.", "I want to understand diplomacy between nations."],
}


def main():
    docs = prepare()
    cases = [(k, q) for k, questions in CASES.items() for q in questions]
    queries = generate_embeddings([QUERY_PREFIX + q for _, q in cases])
    positions = []
    report = []
    for (code, question), v in zip(cases, queries, strict=True):
        hits = rank(v, docs, limit=10)
        order = [r["cip_code"] for r in hits]
        position = order.index(code) + 1
        positions.append(position)
        row = {"question": question, "expected": MAJORS[code], "expected_rank": position}
        for i, hit in enumerate(hits[:3], 1):
            row[f"major_{i}"] = hit["name"]
            row[f"similarity_{i}"] = round(hit["similarity"], 5)
        report.append(row)
        print(f"{question} | {MAJORS[order[0]]} | expected rank {position}")
    path = Path(__file__).resolve().parents[1] / "data" / "major_evaluation.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=report[0])
        writer.writeheader()
        writer.writerows(report)
    print(f"Top 1: {positions.count(1)}/{len(cases)}. Top 3: {sum(p <= 3 for p in positions)}/{len(cases)}.")


if __name__ == "__main__":
    main()
