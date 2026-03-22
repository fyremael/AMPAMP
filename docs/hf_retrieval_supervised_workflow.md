# Hugging Face Supervised Retrieval Workflow

This workflow trains a torch-first GRAB reranker on retrieval qrels and compares it against a matched learned dense baseline.

## What It Does

1. Load a Hugging Face retrieval dataset with:
   - shared `corpus`
   - `queries`
   - train qrels
   - eval qrels
2. Encode the corpus and queries with either:
   - the deterministic hash encoder
   - a Hugging Face transformer encoder
3. Build static candidate pools from frozen dense retrieval
4. Train:
   - a learned dense baseline with query/document projections
   - an `HSGRAB` or `HybridGRAB` reranker with the same projection capacity
5. Evaluate both on the eval qrels split with `nDCG@k`, `Recall@k`, and `MRR@k`

## Important Design Choices

- The dense baseline is trainable and matched for projection capacity. This keeps the comparison honest; the question is whether GRAB adds value beyond a learned dense reranker.
- Train candidate pools inject missing positive documents when needed so the optimizer can see relevant evidence.
- Eval candidate pools do not inject positives. They stay faithful to the frozen first-stage retriever, so eval metrics still reflect realistic reranking conditions.
- The workflow remains candidate-pool reranking, not ANN retrieval over millions of documents.

## Metrics

The reports include:

- `ndcg_at_k`
- `recall_at_k`
- `mrr_at_k`
- `positive_mass_mean`
- train/eval loss traces
- optimizer summaries
- candidate-pool hit and recall diagnostics

## Quickstart

```bash
python scripts/run_grab_hf_retrieval_supervised.py --module hybrid --dataset mteb/scifact --encoder transformer --transformer-model sentence-transformers/multi-qa-MiniLM-L6-cos-v1 --candidate-pool-size 256 --train-epochs 25 --device cuda --output-json reports/hf_scifact_hybrid_supervised.json --output-markdown reports/hf_scifact_hybrid_supervised.md
```

## Current Read

On SciFact with `sentence-transformers/multi-qa-MiniLM-L6-cos-v1` and pool size `256`:

- `HybridGRAB` beat the matched learned dense baseline on `nDCG@10`
- `HSGRAB` also edged past the baseline, but much more narrowly and with a less aligned training loss story

That makes supervised retrieval the first retrieval setting in this repo where GRAB is clearly doing useful work beyond “do no harm”.
