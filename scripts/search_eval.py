#!/usr/bin/env python3
"""How well does search find what the index says is there?  (run in rag-search's own environment)

    PYTHONPATH=src "$(uv tool dir)/rag-search-local/bin/python" scripts/search_eval.py [--rerank] [--n 25] [--seed 7]
                                                                                       [--save FILE] [--against FILE]

Needs no labels: the queries and their right answers are made from the published index, read-only, each time it runs.
Every query is searched over ALL collections, as a client that names none does.

* heading     the heading of one passage (found once in its collection), for every collection of documents: is its document in
              the top 20, and how high (MRR)?
* place       "photos in TOWN": how many of the top 10 were taken there (by the photograph's own Area line)?
* month       "photos from March 2024": how many of the top 10 were taken in that month?
* album       the name of a folder of photographs: how many of the top 10 are in it?
* thing+place "tiger in TOWN": how many of the top 10 have both, by the description's tags and the Area line?
* script      a few words of a passage in an Indian script: is its document in the top 20?

Without ``--rerank`` the reranker is not loaded: that isolates retrieval and fusion and takes about a minute.
``--save`` keeps the figures (numbers only); ``--against`` prints them beside this run's.  Nothing from the documents is printed or stored.
"""

from __future__ import annotations

import argparse
import calendar
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Any

COLOURS = {"green", "blue", "white", "red", "black", "brown", "people", "person", "yellow", "gray", "grey", "orange"}
INDIC = re.compile(r"[\u0900-\u0DFF]")
MEDIA = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp", ".heic", ".heif", ".mov", ".mp4", ".m4v", ".3gp", ".avi"}


def doc_of(m: dict[str, Any]) -> str:
    return m.get("doc_path") or m.get("file_name", "")


def facts(gen: Any) -> dict[tuple[str, str], dict[str, Any]]:
    """What the index itself says of each photograph and video."""
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for coll in gen.collections():
        for n in gen.get(coll).nodes:
            m, t = n["metadata"], n["text"]
            if PurePosixPath(m.get("source_name", "")).suffix.lower() not in MEDIA:
                continue
            r = out.setdefault((coll, doc_of(m)), {"area": set(), "tags": set(), "folder": str(PurePosixPath(doc_of(m)).parent)})
            if g := re.search(r"^- Taken: (\d{4})-(\d\d)-", t, re.M):
                r["ym"] = (int(g[1]), int(g[2]))
            if g := re.search(r"^- Area: (.+)$", t, re.M):
                r["area"] |= {x.strip() for x in g[1].split(",")[:-1]}
            if g := re.search(r"^- Things seen[^:]*: (.+)$", t, re.M):
                r["tags"] |= {x.strip() for x in g[1].split(",")}
    return out


def make_queries(gen: Any, n: int, seed: int) -> list[tuple[str, str, set[tuple[str, str]]]]:
    """(family, query, right documents)."""
    out: list[tuple[str, str, set[tuple[str, str]]]] = []
    recs = facts(gen)
    media = Counter(c for c, _ in recs)
    for coll in gen.collections():
        nodes, rng = gen.get(coll).nodes, random.Random(f"{seed}{coll}")
        if media[coll] * 2 < len({doc_of(x["metadata"]) for x in nodes}):
            seen = Counter(x["metadata"].get("heading", "") for x in nodes)
            once = [x for x in nodes if seen[x["metadata"].get("heading", "")] == 1
                    and 4 <= len(x["metadata"].get("heading", "").split()) <= 12]
            for x in rng.sample(once, min(n, len(once))):
                q = " ".join(re.sub(r"[*#_`|]", " ", x["metadata"]["heading"]).split())
                out.append((f"heading {coll}", q, {(coll, doc_of(x["metadata"]))}))
        indic = [x for x in nodes if len(INDIC.findall(x["text"])) >= 20]
        for x in rng.sample(indic, min(n, len(indic))):
            words = [w for w in re.split(r"[\s|*#.,;:()\[\]\u0964-]+", x["text"]) if len(INDIC.findall(w)) >= 3][:40]
            if len(words) >= 3:
                at = rng.randrange(len(words) - 2)
                out.append(("script", " ".join(words[at:at + 3]), {(coll, doc_of(x["metadata"]))}))

    def family(name: str, groups: dict[Any, set[tuple[str, str]]], words: Any, least: int, most: int = 10**9) -> None:
        keys = sorted(k for k, v in groups.items() if least <= len(v) <= most)
        for k in random.Random(f"{seed}{name}").sample(keys, min(n, len(keys))):
            out.append((name, words(k), groups[k]))

    place, month, album, both = (defaultdict(set) for _ in range(4))
    for key, r in recs.items():
        towns = {a for a in r["area"] if re.fullmatch(r"[A-Z][a-z]+", a)}
        for a in towns:
            place[a].add(key)
            for t in r["tags"] - COLOURS:
                both[a, t].add(key)
        if "ym" in r and r["ym"][0] > 2004:
            month[r["ym"]].add(key)
        leaf = PurePosixPath(r["folder"]).name
        if len(re.findall(r"[^\W\d_]{3,}", leaf)) >= 2:
            album[key[0], r["folder"]].add(key)
    family("place", place, lambda a: f"photos in {a}", 10, 800)
    family("month", month, lambda ym: f"photos from {calendar.month_name[ym[1]]} {ym[0]}", 10)
    family("album", album, lambda k: " ".join(re.sub(r"[_\-]", " ", PurePosixPath(k[1]).name).split()), 5)
    family("thing+place", both, lambda k: f"{k[1]} in {k[0]}", 5)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--n", type=int, default=25, help="queries per family (and per collection of documents)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--rerank", action="store_true", help="with the reranker (2-3 s a query)")
    ap.add_argument("--only", default="", help="families to run, by the start of their names, comma separated")
    ap.add_argument("--save", help="write the figures here (JSON, numbers only)")
    ap.add_argument("--against", help="figures saved by an earlier run, to print beside these")
    a = ap.parse_args(argv)
    from rag_search.core.search import SearchEngine
    from rag_search.paths import get_paths

    eng = SearchEngine(get_paths(), rerank=a.rerank)
    eng.load_models()
    eng.load_pictures()
    gen = eng.prepare_generation()
    if gen is None:
        print("nothing is published", file=sys.stderr)
        return 1
    eng.install(gen)
    stages = None if a.rerank else ["bm25", "dense", "pictures"]
    want = tuple(filter(None, a.only.split(",")))
    score: dict[str, list[float]] = defaultdict(list)
    ms: list[float] = []
    for fam, q, right in make_queries(gen, a.n, a.seed):
        if want and not fam.startswith(want):
            continue
        known = fam.startswith(("heading", "script"))
        t = time.perf_counter()
        res = eng.search(q, top_k=20 if known else 10, stages=stages)["results"]
        ms.append((time.perf_counter() - t) * 1000)
        got = [(r["collection"], r["doc"]) for r in res]
        if known:
            at = next((i for i, g in enumerate(got, 1) if g in right), 0)
            for name in dict.fromkeys((fam, fam.split()[0])):
                score[f"{name} | recall@20"].append(float(at > 0))
                score[f"{name} | MRR"].append(1 / at if at else 0.0)
        else:
            score[f"{fam} | P@10"].append(len(set(got) & right) / min(10, len(right)))
    old = json.loads(Path(a.against).read_text()) if a.against else {}
    figures = {k: [round(sum(v) / len(v), 3), len(v)] for k, v in sorted(score.items())}
    figures["time | median ms"] = [round(sorted(ms)[len(ms) // 2], 1), len(ms)] if ms else [0, 0]
    print(f"{'':<44}{'queries':>8}{'before' if old else '':>9}{'now':>9}")
    for k, (v, count) in figures.items():
        print(f"{k:<44}{count:>8}{old.get(k, [''])[0]:>9}{v:>9}")
    if a.save:
        Path(a.save).write_text(json.dumps(figures, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
