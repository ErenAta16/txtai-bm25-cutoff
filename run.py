# /// script
# requires-python = "==3.12.*"
# dependencies = [
#   "numpy==2.5.5", "scipy==1.18.1", "sqlalchemy==2.1.9", "faiss-cpu==1.16.0",
#   "msgpack==1.2.4", "regex==2026.11.24", "pyyaml==6.0.4", "torch==2.15.0",
#   "transformers==5.24.1", "pillow==13.0.0",
# ]
# ///
"""Reproduce txtai #1755 and measure the cost of keeping ties at the cutoff."""

import csv
import hashlib
import importlib.util
import io
import json
import os
import platform
import random
import subprocess
import sys
import tempfile
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch
from urllib.request import urlopen

import numpy as np

ROOT = Path(__file__).resolve().parent
REVISION = "724bc5786cb562cbca216b07d416a9d3b31d0747"
DATA_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
DATA_SHA256 = "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165"
LIMIT = 10


def scoring_methods(checkout):
    def git(*args):
        subprocess.run(["git", "-C", str(checkout), *args], check=True)

    git("init", "-q")
    git("fetch", "-q", "--depth=1", "https://github.com/neuml/txtai.git", REVISION)
    git("checkout", "-q", "--detach", "FETCH_HEAD")
    source = checkout / "src/python"
    sys.path.insert(0, str(source))
    from txtai import Embeddings
    from txtai.scoring import terms

    assert Path(terms.__file__).resolve().is_relative_to(source)
    git("apply", str(ROOT / "cutoff.patch"))
    spec = importlib.util.spec_from_file_location("txtai.scoring.cutoff_trial", terms.__file__)
    trial = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trial)
    return Embeddings, {"stock": terms.Terms.topn, "patched": trial.Terms.topn}


def small_example(embeddings, methods):
    documents = [("alpha1", "alpha alpha"), ("alpha2", "alpha"), ("beta1", "beta"),
                 ("beta2", "beta"), ("winner", "gamma common"), ("twin", "gamma other")]
    documents.extend((str(i), "common" if i < 2 else "other") for i in range(14))
    results = {}
    for order in ("original", "swapped"):
        if order == "swapped":
            documents[4], documents[5] = documents[5], documents[4]
        with embeddings(content=True, keyword=True) as index:
            index.index(documents)
            hits = {}
            for name, method in methods.items():
                terms = index.scoring.terms
                terms.topn = method.__get__(terms)
                hit = index.search("alpha beta gamma common", 1)[0]
                hits[name] = {"id": hit["id"], "score": hit["score"]}
            results[order] = hits
    return results


def scifact():
    with urlopen(DATA_URL, timeout=120) as response:
        archive = response.read()
    if hashlib.sha256(archive).hexdigest() != DATA_SHA256:
        raise ValueError("The SciFact archive differs from the one used in this experiment.")
    selected = set((ROOT / "update-ids.txt").read_text().splitlines())
    with zipfile.ZipFile(io.BytesIO(archive)) as data:
        def records(name):
            return map(json.loads, data.read("scifact/" + name).splitlines())

        queries = {row["_id"]: row["text"] for row in records("queries.jsonl")}
        judgments = data.read("scifact/qrels/test.tsv").decode().splitlines()
        ids = sorted({row["query-id"] for row in csv.DictReader(judgments, delimiter="\t")})
        versions = [{}, {}, {}]
        for row in records("corpus.jsonl"):
            uid, title, abstract = row["_id"], row["title"], row["text"]
            sections = [[title + " " + abstract]] * 3
            if uid in selected:
                words = abstract.split()
                third = len(words) // 3
                first = " ".join(words[:third])
                middle = " ".join(words[third:2 * third])
                last = " ".join(words[2 * third:])
                sections = [[title, abstract], [title, first, last], [title, middle]]
            for version, parts in zip(versions, sections):
                version[uid] = parts
    corpus_ids = versions[0].keys()
    sample = sorted(corpus_ids, key=lambda uid: hashlib.sha256(f"scifact-bm25-v1:{uid}".encode()).digest())
    if len(ids) != 300 or len(corpus_ids) != 5183 or selected != set(sample[:518]):
        raise ValueError("The corpus, test queries or update sample differs from the reference.")
    return {qid: queries[qid] for qid in ids}, versions, selected


def rows(version, selection=None):
    return [(uid, text) for uid, sections in version.items()
            if selection is None or uid in selection for text in sections]


def compare(index, query, methods):
    terms = index.scoring.terms
    merge = terms.merge
    observations = []

    def record_size(scores, matches, hasscores, skipped):
        # Stock txtai has already removed nonpositive candidates at this point.
        # A full pool here means its cutoff was positive.
        cap = 5 * LIMIT
        checked = bool(skipped and hasscores and cap < len(scores) and len(matches) == cap)
        observations.append((len(matches), checked))
        return merge(scores, matches, hasscores, skipped)

    hits = []
    with patch.object(terms, "merge", record_size):
        for method in methods.values():
            terms.topn = method.__get__(terms)
            hits.append([(hit["id"], hit["score"]) for hit in index.search(query, LIMIT)])
    (stock_size, checked), (patched_size, _) = observations
    assert patched_size >= stock_size and (patched_size == stock_size or checked)
    return checked, patched_size > stock_size, hits


def benchmark(index, methods, output):
    queries, versions, selected = scifact()
    index.index(rows(versions[0]))
    counts, differences = [], []
    measurements = []
    with (output / "timings.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["update", "round", "method", "query_id", "checked_cutoff", "expanded", "elapsed_ns"])
        for step, version in enumerate((1, 2, 0, 1, 2, 0, 1, 2), 1):
            state = versions[version]
            index.upsert(rows(state, selected))
            stored = index.database.cursor.execute("SELECT id, text FROM sections")
            assert Counter(stored) == Counter(rows(state))
            checked, expanded = {}, {}
            for qid, query in queries.items():
                checked[qid], expanded[qid], hits = compare(index, query, methods)
                if hits[0] != hits[1]:
                    differences.append(dict(update=step, query=qid, stock=hits[0], patched=hits[1]))
            counts.append(sum(expanded.values()))
            for repeat in range(4):
                order = list(queries)
                random.Random(step * 100 + repeat).shuffle(order)
                arms = list(methods.items())
                if (step + repeat) % 2:
                    arms.reverse()
                for name, method in arms:
                    terms = index.scoring.terms
                    terms.topn = method.__get__(terms)
                    for qid in order:
                        start = perf_counter_ns()
                        index.search(queries[qid], LIMIT)
                        elapsed = perf_counter_ns() - start
                        writer.writerow([step, repeat, name, qid, checked[qid], expanded[qid], elapsed])
                        measurements.append((name, checked[qid], expanded[qid], elapsed / 1e6))
            print(f"Update {step}/8: {counts[-1]} searches admitted extra candidates.", flush=True)
    def latency(only_checked):
        result = {}
        for name in methods:
            values = [ms for arm, checked, expanded, ms in measurements
                      if arm == name and not expanded and (checked or not only_checked)]
            p50, p95 = np.percentile(values, [50, 95])
            result[name] = dict(n=len(values), p50_ms=p50, p95_ms=p95)
        return result

    return dict(expanded=counts, differences=differences, latency_without_expansion=latency(False),
                latency_checked_without_expansion=latency(True))


def main():
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = ROOT / "runs" / stamp
    output.mkdir(parents=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
        embeddings, methods = scoring_methods(Path(temp))
        example = small_example(embeddings, methods)
        print(json.dumps(example), flush=True)
        with embeddings(content=True, keyword=True) as index:
            report = benchmark(index, methods, output)
    report.update(example=example, revision=REVISION, python=platform.python_version(),
                  platform=platform.platform(), numpy=np.__version__, hash_seed=os.getenv("PYTHONHASHSEED"))
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["latency_without_expansion"], indent=2))
    print(f"Results: {output}")
    winners = [example[order][name]["id"] for order in example for name in methods]
    if winners != ["winner", "winner", "alpha1", "winner"] or report["expanded"] != [7, 3, 3, 2, 3, 2, 6, 1] or report["differences"]:
        raise SystemExit("The results differ from the reference run. See summary.json.")


if __name__ == "__main__":
    if os.getenv("PYTHONHASHSEED") != "0":
        subprocess.run([sys.executable, __file__], env={**os.environ, "PYTHONHASHSEED": "0"}, check=True)
    else:
        main()
