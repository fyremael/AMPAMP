# Hugging Face Retrieval Workflow

This workflow evaluates GRAB on MTEB/BEIR-style retrieval datasets exposed through Hugging Face `datasets`.

## What It Does

1. Load a retrieval dataset with:
   - `corpus` documents
   - `queries`
   - `qrels`
2. Encode the corpus and queries with either:
   - a deterministic hash encoder
   - a Hugging Face transformer encoder
3. Build a dense top-k candidate pool per query with raw query-document similarity
4. Rerank that candidate pool with `HSGRAB`, `CSGRAB`, or `HybridGRAB`
5. Compare against the plain dense-retrieval baseline with ranking metrics

## Important Scope

The current implementation is a reranker, not a full ANN retrieval stack.

That means:

- it scores the corpus densely in memory
- it is appropriate for moderate corpora such as `mteb/scifact`
- it is not intended to score millions of documents in one shot without a first-stage retriever

The runner enforces `max_dense_score_elements` so it fails clearly instead of silently overcommitting memory.

## Metrics

The retrieval reports focus on ranking metrics:

- `ndcg_at_k`
- `recall_at_k`
- `mrr_at_k`

They also include candidate-pool diagnostics:

- `candidate_pool_hit_rate`
- `candidate_pool_recall_mean`

Those diagnostics matter because GRAB can only rerank documents that survive the dense first-stage candidate pool.

## Default Hypothesis

By default, the retrieval workflow asks:

- does the selected GRAB module improve `ndcg_at_10` relative to `dense_retrieval`?

This is intentionally stricter than the earlier prototype-classification studies.

## Quickstart

```bash
python scripts/run_grab_hf_retrieval_hypothesis.py --module hybrid --dataset mteb/scifact --encoder hash --candidate-pool-size 64 --output-json reports/hf_scifact_hybrid.json --output-markdown reports/hf_scifact_hybrid.md
```

## Current Read

The first real retrieval run on `mteb/scifact` did not validate the current default GRAB settings:

- `HSGRAB` and `HybridGRAB` underperformed the dense baseline on `nDCG@10`
- `CSGRAB` preserved the dense ranking rather than improving it

This suggests the present torch defaults are better matched to prototype classification and ambiguous memory routing than to immediate dense-retrieval reranking.

## Recommended Next Steps

- keep this workflow as the stronger benchmark gate
- treat SciFact as a negative control until a better retrieval-specific configuration emerges
- if we continue on retrieval, try gentler HS/Hybrid updates, larger candidate pools, or a stronger first-stage encoder before claiming win conditions
