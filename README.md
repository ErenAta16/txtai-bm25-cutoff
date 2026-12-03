# When a BM25 cutoff tie changes the first hit

[txtai #1755](https://github.com/neuml/txtai/issues/1755) asks whether swapping two documents in the index can change the first keyword search result. This experiment compares stock txtai with a five-line change that keeps documents tied at the candidate cutoff until the remaining query terms have been scored.

## Run it

Install Git and [uv](https://docs.astral.sh/uv/), open a terminal in this folder, and run:

```sh
uv run --no-project run.py
```

Each run downloads [the same txtai revision](https://github.com/neuml/txtai/tree/724bc5786cb562cbca216b07d416a9d3b31d0747) and the [BEIR SciFact archive](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip). The script checks the archive's SHA-256 digest and applies `cutoff.patch` in a temporary checkout. The first run also installs Python dependencies, including PyTorch. No GPU or model weights are needed. Results go to `runs/<timestamp>/summary.json` and `timings.csv`. The reference run is under `reference/`.

## The 20-document example

The query is `alpha beta gamma common`, with a result limit of one. The initial search keeps five candidates. Two documents tie for the last spot: `winner` contains “gamma common” and `twin` contains “gamma other”. Only the former gains points when txtai scores “common”. Swap their insertion positions and run the same query again.

| Insertion order | Stock first hit | Patched first hit |
| --- | --- | --- |
| `winner` before `twin` | winner | winner |
| `twin` before `winner` | alpha1 | winner |

The patch reads the cutoff from the partition used by txtai. When there are still terms to score and another document shares a positive cutoff score, it passes all documents at or above that score to the next stage. Checking for that tie takes an extra pass over the score array even when no extra document qualifies. A large tie can also make final scoring more expensive.

## How often did it matter on SciFact?

We used all 300 test queries and all 5,183 documents. We updated the same 518 documents at each step. Their IDs are in `update-ids.txt`, selected by sorting the SHA-256 hashes of `scifact-bm25-v1:<id>` and taking the first tenth of the corpus. These are synthetic section edits. The untouched documents keep their title and abstract in a single section.

For the selected documents, the initial index stores the title and full abstract separately. The next two versions keep the title and either the outer thirds of the abstract or just its middle third. We cycle through those versions and the original for eight updates. After each update the script checks the stored sections, then compares the ordered IDs and scores of the first ten results on the same index. It records how many candidates reach final scoring before it starts the timer.

Of the 2,400 query–index pairs, 27 admitted extra candidates. None changed the top ten or their scores. The eight steps reuse the same 300 queries. These counts describe this workload and do not estimate how often other corpora will see a different result.

## Reading the timings

Each update has four timed rounds. Both methods see the same shuffled query order in a round, and the method that runs first alternates. Each measurement covers one call to `Embeddings.search`. Indexing, result comparison and CSV writes are outside the timer. The CSV contains 19,200 measurements. The summary reports pooled p50 and p95 in milliseconds for the searches where the candidate pool stayed the same size. In the CSV, `expanded` describes the comparison for that query and update, and applies to both timings.

Some searches in the pooled comparison never reach the extra scan. To measure searches that pay for the check and gain no candidates, filter the CSV to `checked_cutoff=True` and `expanded=False`. The summary gives p50 and p95 for this subset separately. We classify each query before timing it.

The script exits with an error if the four small-example winners, the expansion counts for the individual updates or the SciFact result comparison differ from the reference. Timings are observations from the machine running the script and have no pass/fail threshold.

In the included Windows run, 2,260 query–index pairs reached the cutoff check and kept the same candidates. Another 27 gained candidates, and 113 skipped the check. For the 2,260 that paid for the scan without gaining candidates, p50 was 2.83 ms on stock txtai and 2.95 ms with the patch. The corresponding p95 values were 4.64 ms and 4.60 ms. These end-to-end timings do not isolate the cost of the scan or establish how it scales. See `reference/packages.txt` for the installed dependencies.
