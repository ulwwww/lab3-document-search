import argparse
import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import chain, groupby, islice
from pathlib import Path

import numpy as np

from encoder import Encoder

ROOT = Path(__file__).resolve().parent
SIZE = 72
OVERLAP = 18
SHORTLIST = 12
SUPPORT = 0.15
TYPES = ("local", "hierarchical", "cross-reference")


@dataclass
class Chunk:
    text: str
    source: str
    owners: dict[str, int]


@dataclass
class SectionMatch:
    score: tuple[float, int]
    chunk_index: int


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def section_words(sections):
    for section in sections:
        for field in ("title", "text"):
            for word in section[field].split():
                yield word, section["section_id"]


def windows(sections):
    remaining = iter(sections)
    first = next(remaining, None)
    if first is None:
        return
    source = first["source"].partition("#")[0]
    stream = section_words(chain((first,), remaining))
    step = SIZE - OVERLAP
    window = list(islice(stream, SIZE))
    while window:
        words, section_ids = zip(*window)
        yield Chunk(" ".join(words), source, dict(Counter(section_ids)))
        incoming = list(islice(stream, step))
        if not incoming:
            return
        window = window[step:] + incoming


def make_chunks(sections):
    by_file = groupby(sections, lambda s: s["source"].split("#")[0])
    flat = [c for _, group in by_file for c in windows(group)]
    bounded = [c for section in sections for c in windows([section])]
    return {"baseline": flat, "structure": bounded}


def chunk_references(indexes):
    rows = []
    for method, chunks in indexes.items():
        for chunk_id, chunk in enumerate(chunks, start=1):
            for section_id, words in chunk.owners.items():
                rows.append(dict(method=method, chunk_id=chunk_id, source=chunk.source,
                                 section_id=section_id, words=words))
    return rows


def number(section_id):
    return tuple(map(int, section_id.split(".")))


def ordered(scores):
    return sorted(scores, key=lambda sid: (-scores[sid][0], -scores[sid][1], number(sid)))


def best_section_matches(similarities, chunks):
    best = {}
    for index, (similarity, chunk) in enumerate(zip(similarities, chunks, strict=True)):
        for section_id, word_count in chunk.owners.items():
            score = (float(similarity), word_count)
            if section_id not in best or score > best[section_id].score:
                best[section_id] = SectionMatch(score, index)
    return best


def rank_sections(similarities, chunks, children, use_tree):
    matches_by_section = best_section_matches(similarities, chunks)
    direct = {sid: match.score for sid, match in matches_by_section.items()}
    scores, boosts = dict(direct), {}
    if use_tree:
        best = ordered(direct)[:SHORTLIST]
        for parent, kids in children.items():
            matches = [sid for sid in best if sid in kids and direct[sid][0] > 0]
            if len(matches) < 2 or 2 * len(matches) < len(kids):
                continue
            first, second = matches[:2]
            combined = direct[first][0] + SUPPORT * direct[second][0]
            if combined > direct[parent][0]:
                scores[parent] = (combined, direct[parent][1])
                boosts[parent] = matches
    ranking = ordered(scores)
    details = []
    for sid in ranking[:10]:
        support = boosts.get(sid, [])
        witness = support[0] if support else sid
        index = matches_by_section[witness].chunk_index
        chunk = chunks[index]
        details.append(dict(section_id=sid, score=round(scores[sid][0], 7),
                            direct_score=round(direct[sid][0], 7), supporting_children=support,
                            evidence_chunk_id=index + 1, evidence_source=chunk.source,
                            evidence_text=chunk.text,
                            evidence_section_words=chunk.owners))
    return ranking, details


def validate(sections, questions):
    by_id = {s["section_id"]: s for s in sections}
    assert len(by_id) == len(sections)
    assert len({q["id"] for q in questions}) == len(questions)
    assert len({q["question"] for q in questions}) == len(questions)
    assert Counter(q["type"] for q in questions) == {kind: 10 for kind in TYPES}
    children = defaultdict(set)
    for s in sections:
        if s["parent_id"] is not None:
            assert s["parent_id"] in by_id
            children[s["parent_id"]].add(s["section_id"])
    for q in questions:
        target = by_id[q["gold_id"]]
        if q["type"] == "hierarchical":
            parts = set(q["parts"])
            assert len(parts) >= 2 and parts <= children[q["gold_id"]], q["id"]
        if q["type"] == "cross-reference":
            source = by_id[q["source_id"]]
            assert source["source"].split("#")[0] != target["source"].split("#")[0], q["id"]
            assert q["link_href"] in source["links"], q["id"]
            assert q["link_href"] == "/book/ru/v2/ch00/" + target["source"].partition("#")[2], q["id"]
    return children


def write_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, methods):
    results = []
    for group in ("all", *TYPES):
        subset = [r for r in rows if group == "all" or r["type"] == group]
        for method in methods:
            ranks = [r[f"{method}_rank"] for r in subset]
            hits = sum(r <= 5 for r in ranks)
            mrr = sum(1 / r for r in ranks if r <= 10) / len(ranks)
            results.append(dict(group=group, method=method, n=len(ranks), hits_at_5=hits,
                                hit_at_5=f"{hits / len(ranks):.6f}", mrr_at_10=f"{mrr:.6f}"))
    return results


def main():
    parser = argparse.ArgumentParser(description="Сравнить два способа поиска по русскому изданию Pro Git")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sections = read_json(ROOT / "sections.json")
    questions = read_json(ROOT / "questions.json")
    children = validate(sections, questions)
    indexes = make_chunks(sections)
    model = Encoder()
    queries = model.encode([q["question"] for q in questions], kind="query")

    rows = [dict(id=q["id"], type=q["type"], question=q["question"], gold_id=q["gold_id"])
            for q in questions]
    runs = {q["id"]: {} for q in questions}
    ids = {s["section_id"] for s in sections}
    for method, chunks in indexes.items():
        assert {sid for chunk in chunks for sid in chunk.owners} == ids
        vectors = model.encode([c.text for c in chunks], kind="passage")
        for matrix in (vectors, queries):
            assert np.isfinite(matrix).all()
            assert np.allclose(np.linalg.norm(matrix, axis=1), 1.0, atol=1e-4)
        scores = queries @ vectors.T
        for row, query_scores in zip(rows, scores, strict=True):
            ranking, evidence = rank_sections(query_scores, chunks, children, method == "structure")
            row[f"{method}_rank"] = ranking.index(row["gold_id"]) + 1
            runs[row["id"]][method] = evidence

    stats = dict(html_pages=len({s["source"].split("#")[0] for s in sections}),
                 sections=len(sections), vector_dimensions=queries.shape[1], window_words=SIZE,
                 overlap_words=OVERLAP, shortlist=SHORTLIST, second_child_weight=SUPPORT,
                 chunks={m:len(chunks) for m,chunks in indexes.items()},
                 boundary_crossing_windows=sum(len(c.owners)>1 for c in indexes["baseline"]))
    write_json(args.out / "index_stats.json", stats)
    write_json(args.out / "top10.json", runs)
    write_table(args.out / "chunk_map.csv", chunk_references(indexes))
    write_table(args.out / "questions.csv", rows)
    metrics = summarize(rows, indexes)
    write_table(args.out / "metrics.csv", metrics)
    for m in metrics:
        print(f'{m["group"]:16} {m["method"]:10} Hit@5 {m["hit_at_5"]}  MRR@10 {m["mrr_at_10"]}')


if __name__ == "__main__":
    main()
