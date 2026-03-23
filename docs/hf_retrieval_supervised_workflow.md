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
   - using chunked dense top-k search automatically when the full score matrix would be too large
4. Train:
   - a learned dense baseline with query/document projections
   - an `HSGRAB` or `HybridGRAB` reranker with the same projection capacity
5. Evaluate both on the eval qrels split with `nDCG@k`, `Recall@k`, and `MRR@k`

## Important Design Choices

- The dense baseline is trainable and matched for projection capacity. This keeps the comparison honest; the question is whether GRAB adds value beyond a learned dense reranker.
- `HybridGRAB` supervised reranking now blends GRAB scores as a bounded residual correction on top of the frozen dense similarity. This keeps strong encoder runs anchored to the first-stage ranking instead of forcing GRAB to replace it outright.
- Train candidate pools inject missing positive documents when needed so the optimizer can see relevant evidence.
- Eval candidate pools do not inject positives. They stay faithful to the frozen first-stage retriever, so eval metrics still reflect realistic reranking conditions.
- Empty corpus rows are dropped and qrels pointing at those rows are filtered out. This matters for public datasets like `mteb/fiqa`, which include a small number of blank documents.
- Split evaluation is batched. Larger supervised studies no longer try to score an entire train or eval split in one forward pass.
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

For larger corpora, lower `--max-dense-score-elements` if you want smaller dense score blocks during candidate-pool construction.

## Current Read

On SciFact with `sentence-transformers/multi-qa-MiniLM-L6-cos-v1` and pool size `256`:

- `HybridGRAB` beat the matched learned dense baseline on `nDCG@10`
- `HSGRAB` also edged past the baseline, but much more narrowly and with a less aligned training loss story

That makes supervised retrieval the first retrieval setting in this repo where GRAB is clearly doing useful work beyond “do no harm”.

On the larger `mteb/fiqa` benchmark with the same encoder and pool size:

- Under honest best-checkpoint selection, the original trainable Hybrid setup no longer looked like a real win: both dense and Hybrid peaked at epoch `0`.
- The main Hybrid path now uses residual score blending over the frozen dense similarity. With the default Hybrid geometry plus `--hybrid-score-blend-init 0.2`, it recovers a small but reproducible `dev` win on `nDCG@10` (`0.3761` vs `0.3756`) while keeping gradients clean.
- That FiQA gain is still modest, and it currently comes from a stabilized zero-shot residual blend rather than from strong supervised adaptation after epoch `0`.
- `HSGRAB` still belongs on a separate stabilization track: the large HS gains seen earlier depended on an auxiliary coefficient loss that drove heavy clipping, while removing that auxiliary term removed the ranking gain.

That is the current decision signal: continue optimizing `HybridGRAB` on the main retrieval path, and treat HS retrieval as a separate stabilization problem until its auxiliary objective is better aligned with reranking quality.
