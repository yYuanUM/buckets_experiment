# Where does GCN beat MLP? Accuracy by local homophily

A small reproduction of the core observation in Loveland et al., *On Performance Discrepancies Across Local Homophily Levels in Graph Neural Networks* (LoG 2023): a GNN's advantage over a graph-agnostic MLP depends on each node's **local** homophily, not just the graph's global homophily.

![GCN vs MLP accuracy by local homophily bucket](local_homophily_buckets.png)

## Setup

- **Local homophily** of node `v`: fraction of `v`'s neighbors that share `v`'s label (graph made undirected). No isolated test nodes occur in either dataset.
- **Datasets**
  - Cora (`Planetoid`), edge homophily 0.81. 10 random 60/20/20 splits (full-supervised setting as in H2GCN).
  - roman-empire (`HeterophilousGraphDataset`, Platonov et al., ICLR 2023), edge homophily 0.05. The 10 provided 50/25/25 splits.
- **Models**: 2-layer GCN and 2-layer MLP with identical hyperparameters: hidden 64, dropout 0.5, Adam lr 0.01, weight decay 5e-4, 300 epochs, model selected by best validation accuracy. No tuning.
- **Evaluation**: test nodes are bucketed into `[0,.2) [.2,.4) [.4,.6) [.6,.8) [.8,1]`; we report per-bucket accuracy, mean ± std over the 10 splits, and the average number of test nodes per bucket.

## Results

| Dataset | Model | Overall | [0,.2) | [.2,.4) | [.4,.6) | [.6,.8) | [.8,1] |
|---|---|---|---|---|---|---|---|
| Cora | MLP | 0.771 | **0.513** | **0.425** | 0.627 | 0.720 | 0.837 |
| Cora | GCN | **0.887** | 0.251 | 0.326 | **0.743** | **0.937** | **0.986** |
| Cora | test nodes / split | 542 | 34 | 23 | 43 | 53 | 389 |
| roman-empire | MLP | **0.646** | **0.676** | 0.352 | 0.539 | 0.281 | 0.218 |
| roman-empire | GCN | 0.458 | 0.444 | **0.537** | **0.631** | **0.665** | **0.509** |
| roman-empire | test nodes / split | 5666 | 5045 | 364 | 200 | 42 | 16 |

## Takeaways

1. **The advantage flips with local homophily, in both graphs.** On homophilous Cora, GCN wins overall by 12 points, yet on its ~10% of test nodes with local homophily below 0.4 it is clearly *worse* than the MLP (0.25 vs 0.51 in the lowest bucket). On heterophilous roman-empire the mirror image holds: GCN loses overall by 19 points, but wins on the minority of nodes with local homophily ≥ 0.2.
2. **Global metrics hide this.** Both overall numbers are dominated by the majority bucket ([.8,1] for Cora, [0,.2) for roman-empire, ~72% and ~89% of test nodes). A model that looks best overall can still be the wrong choice for a sizeable, identifiable subset of nodes.
3. **Bucket accuracy is not only about structure.** On roman-empire the MLP, which never sees edges, still varies from 0.22 to 0.68 across buckets. Buckets likely differ in class composition (some word roles in roman-empire probably tend to sit next to the same role more than others), so part of the per-bucket gap reflects which classes land in each bucket, not just how the GNN aggregates. Controlling for this is a natural next step.

## Caveats

- Plain GCN with no residual / ego-feature separation is known to underperform on roman-empire (Platonov et al. report much stronger GNN numbers with residual connections and tuning). The point here is the *relative* trend across buckets, not absolute accuracy.
- High-homophily buckets on roman-empire and low-homophily buckets on Cora are small (16–53 nodes per split), hence the wide error bands.
- Local homophily is computed with true labels of all neighbors, including test nodes. It is an analysis tool, not something a model could use at inference time.

## Next steps

- Add a heterophily-aware model (H2GCN, or GraphSAGE with separate ego/neighbor weights) as a third curve.
- Use 2-hop local homophily, to see whether nodes that are heterophilous at 1 hop are recoverable from 2-hop neighborhoods.
- On a text-attributed graph, add an MLP on LLM text embeddings: in which local-homophily range does text add the most over structure? This is the question behind node-aware GNN–LLM fusion (*Glance for Context*, 2025).

## Reproduce

```bash
pip install -r requirements.txt
python run.py --dataset cora
python run.py --dataset roman-empire
python plot.py
```

`run.py` writes `results/<dataset>.json`; `plot.py` writes `local_homophily_buckets.png`. Both run on CPU in well under an hour.
