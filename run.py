"""GCN vs MLP accuracy bucketed by node-level local homophily.

Local homophily of node v = fraction of v's neighbors that share v's label
(Loveland et al., LoG 2023). Isolated nodes are reported separately.
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.datasets import HeterophilousGraphDataset, Planetoid
from torch_geometric.nn import GCNConv
from torch_geometric.utils import degree, to_undirected

# github.com is not always reachable; raw.githubusercontent.com serves the same files.
Planetoid.url = "https://raw.githubusercontent.com/kimiyoung/planetoid/master/data"
HeterophilousGraphDataset.url = "https://raw.githubusercontent.com/yandex-research/heterophilous-graphs/main/data"

BINS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0 + 1e-9]
BIN_LABELS = ["[0,.2)", "[.2,.4)", "[.4,.6)", "[.6,.8)", "[.8,1]"]


class MLP(torch.nn.Module):
    def __init__(self, d_in, d_hid, d_out, dropout):
        super().__init__()
        self.lin1 = torch.nn.Linear(d_in, d_hid)
        self.lin2 = torch.nn.Linear(d_hid, d_out)
        self.dropout = dropout

    def forward(self, x, edge_index):
        x = F.dropout(x, self.dropout, self.training)
        x = F.relu(self.lin1(x))
        x = F.dropout(x, self.dropout, self.training)
        return self.lin2(x)


class GCN(torch.nn.Module):
    def __init__(self, d_in, d_hid, d_out, dropout):
        super().__init__()
        self.conv1 = GCNConv(d_in, d_hid)
        self.conv2 = GCNConv(d_hid, d_out)
        self.dropout = dropout

    def forward(self, x, edge_index):
        x = F.dropout(x, self.dropout, self.training)
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, self.dropout, self.training)
        return self.conv2(x, edge_index)


def load(name, root):
    if name == "cora":
        data = Planetoid(root, "Cora")[0]
        # 10 random 60/20/20 splits (full-supervised setting, as in H2GCN).
        n = data.num_nodes
        g = torch.Generator().manual_seed(0)
        masks = {k: torch.zeros(n, 10, dtype=torch.bool) for k in ("train", "val", "test")}
        for s in range(10):
            perm = torch.randperm(n, generator=g)
            a, b = int(0.6 * n), int(0.8 * n)
            masks["train"][perm[:a], s] = True
            masks["val"][perm[a:b], s] = True
            masks["test"][perm[b:], s] = True
        data.train_mask, data.val_mask, data.test_mask = masks["train"], masks["val"], masks["test"]
    else:
        # Ships with 10 fixed 50/25/25 splits.
        data = HeterophilousGraphDataset(root, name)[0]
    data.edge_index = to_undirected(data.edge_index, num_nodes=data.num_nodes)
    return data


def local_homophily(edge_index, y, n):
    src, dst = edge_index
    same = (y[src] == y[dst]).float()
    deg = degree(src, n)
    h = torch.zeros(n).index_add_(0, src, same)
    h = torch.where(deg > 0, h / deg.clamp(min=1), torch.full_like(h, float("nan")))
    return h


def train_eval(model_cls, data, split, args, seed):
    torch.manual_seed(seed)
    tr, va, te = data.train_mask[:, split], data.val_mask[:, split], data.test_mask[:, split]
    model = model_cls(data.num_features, args.hidden, int(data.y.max()) + 1, args.dropout)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    best_val, best_pred = -1, None
    for _ in range(args.epochs):
        model.train()
        opt.zero_grad()
        out = model(data.x, data.edge_index)
        F.cross_entropy(out[tr], data.y[tr]).backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            pred = model(data.x, data.edge_index).argmax(-1)
        val = (pred[va] == data.y[va]).float().mean().item()
        if val > best_val:
            best_val, best_pred = val, pred
    correct = (best_pred == data.y) & te
    return correct, te


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="cora")
    p.add_argument("--root", default="data")
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--wd", type=float, default=5e-4)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--splits", type=int, default=10)
    p.add_argument("--out", default="results")
    args = p.parse_args()

    data = load(args.dataset, args.root)
    h = local_homophily(data.edge_index, data.y, data.num_nodes)
    bucket = torch.bucketize(torch.nan_to_num(h, nan=-1.0), torch.tensor(BINS[1:-1]), right=True)
    bucket[torch.isnan(h)] = -1  # isolated nodes

    res = {"dataset": args.dataset, "bins": BIN_LABELS, "global_edge_homophily":
           (data.y[data.edge_index[0]] == data.y[data.edge_index[1]]).float().mean().item()}
    for name, cls in (("MLP", MLP), ("GCN", GCN)):
        per_split, overall = [], []
        for s in range(args.splits):
            correct, te = train_eval(cls, data, s, args, seed=s)
            overall.append(correct.sum().item() / te.sum().item())
            row = []
            for b in range(len(BIN_LABELS)):
                m = te & (bucket == b)
                row.append(correct[m].sum().item() / m.sum().item() if m.sum() > 0 else float("nan"))
            per_split.append(row)
        acc = np.array(per_split)
        res[name] = {"overall_mean": float(np.mean(overall)), "overall_std": float(np.std(overall)),
                     "bucket_mean": np.nanmean(acc, 0).tolist(), "bucket_std": np.nanstd(acc, 0).tolist()}
        print(f"{name}: overall {np.mean(overall):.3f} ± {np.std(overall):.3f}")

    # Test-node counts per bucket, averaged over splits.
    counts = [(data.test_mask[:, :args.splits] & (bucket == b)[:, None]).sum().item() / args.splits
              for b in range(len(BIN_LABELS))]
    res["test_nodes_per_bucket"] = counts
    res["isolated_test_nodes"] = (data.test_mask[:, :args.splits] & (bucket == -1)[:, None]).sum().item() / args.splits
    for i, lab in enumerate(BIN_LABELS):
        print(f"{lab:>8}  n={counts[i]:7.1f}  MLP {res['MLP']['bucket_mean'][i]:.3f}  GCN {res['GCN']['bucket_mean'][i]:.3f}")

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, f"{args.dataset}.json"), "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
