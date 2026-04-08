"""
Copyright (c) 2025 - Institute of Chemical Research of Catalonia (ICIQ)

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.

Standalone retrieval evaluation for a trained VibraCLIP (IR+Raman) model.

Computes Recall@1/5/10 and MRR for three retrieval tasks:
  - graph  ↔ IR spectra
  - graph  ↔ Raman spectra
  - graph  ↔ IR+Raman combined  (geometric mean of the two similarities)

Both directions are evaluated for each task (mol→spec and spec→mol).

Usage (from the vibraclip/ directory):
    python evaluate.py \\
        --checkpoint checkpoints/vibraclip_chembl/<run>.ckpt \\
        --db_path    data/chembl_ir_raman.lmdb \\
        --data_root  data \\
        --split      test           # test | val | all
        --output     results.json   # optional; auto-named if omitted
"""

import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from vibraclip.datasets.qm9_dataset import LmdbQM9Dataset, get_dataset_splits
from vibraclip.models.vibraclip_ir_raman import VibraCLIP


# ─── Metric helpers ──────────────────────────────────────────────────────────

def _recall_mrr(query_emb: torch.Tensor, library_emb: torch.Tensor,
                ks=(1, 5, 10), chunk_size: int = 512):
    """
    Memory-efficient Recall@K and MRR for cross-modal retrieval.
    query_emb and library_emb must already be L2-normalised.
    Diagonal of the (N_query × N_library) similarity matrix is the
    ground-truth match (index i ↔ index i).
    """
    N_q = query_emb.shape[0]
    N_lib = library_emb.shape[0]
    max_k = max(ks)

    hits = {k: 0 for k in ks}
    rr_sum = 0.0

    for start in range(0, N_q, chunk_size):
        end = min(start + chunk_size, N_q)
        sim = torch.matmul(query_emb[start:end], library_emb.T)   # (chunk, N_lib)
        labels = torch.arange(start, end, device=sim.device)

        _, topk = sim.topk(min(max_k, N_lib), dim=1)
        for k in ks:
            hits[k] += int((topk[:, :min(k, N_lib)] == labels.unsqueeze(1))
                           .any(dim=1).sum().item())

        true_sims = sim[torch.arange(end - start, device=sim.device), labels]
        ranks = (sim >= true_sims.unsqueeze(1)).sum(dim=1)   # 1-based rank
        rr_sum += (1.0 / ranks.float()).sum().item()

    recalls = {k: hits[k] / N_q for k in ks}
    mrr = rr_sum / N_q
    return recalls, mrr


def _bidir_metrics(mol_emb, spec_emb, ks=(1, 5, 10)):
    """Compute both mol→spec and spec→mol, then average."""
    m2s_rec, m2s_mrr = _recall_mrr(mol_emb, spec_emb, ks)
    s2m_rec, s2m_mrr = _recall_mrr(spec_emb, mol_emb, ks)

    out = {}
    for k in ks:
        out[f"mol2spec_R@{k}"] = m2s_rec[k]
        out[f"spec2mol_R@{k}"] = s2m_rec[k]
        out[f"avg_R@{k}"] = 0.5 * (m2s_rec[k] + s2m_rec[k])
    out["mol2spec_MRR"] = m2s_mrr
    out["spec2mol_MRR"] = s2m_mrr
    out["avg_MRR"] = 0.5 * (m2s_mrr + s2m_mrr)
    return out


def _fmt(metrics):
    lines = []
    for k in [1, 5, 10]:
        lines.append(
            f"  R@{k:<2}  mol→spec={metrics[f'mol2spec_R@{k}']:.4f}  "
            f"spec→mol={metrics[f'spec2mol_R@{k}']:.4f}  "
            f"avg={metrics[f'avg_R@{k}']:.4f}"
        )
    lines.append(
        f"  MRR   mol→spec={metrics['mol2spec_MRR']:.4f}  "
        f"spec→mol={metrics['spec2mol_MRR']:.4f}  "
        f"avg={metrics['avg_MRR']:.4f}"
    )
    return "\n".join(lines)


# ─── Embedding extraction ─────────────────────────────────────────────────────

@torch.no_grad()
def extract_embeddings(model, loader, device):
    """
    Run the model over all batches and collect L2-normalised embeddings
    for all three modalities.

    Returns:
        graph_emb : (N, D) float32 CPU tensor
        ir_emb    : (N, D) float32 CPU tensor
        raman_emb : (N, D) float32 CPU tensor
    """
    model.eval()
    graph_embs, ir_embs, raman_embs = [], [], []

    for batch in tqdm(loader, desc="Extracting embeddings"):
        batch = batch.to(device)
        g_emb, ir_emb, ram_emb = model.forward(batch)
        # L2-normalise before storing
        graph_embs.append(F.normalize(g_emb, dim=-1).cpu())
        ir_embs.append(F.normalize(ir_emb, dim=-1).cpu())
        raman_embs.append(F.normalize(ram_emb, dim=-1).cpu())

    return (
        torch.cat(graph_embs, dim=0),
        torch.cat(ir_embs, dim=0),
        torch.cat(raman_embs, dim=0),
    )


# ─── CLI ─────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Evaluate a trained VibraCLIP checkpoint on retrieval metrics"
    )
    p.add_argument("--run_name", default=None,
                   help="Experiment id used during training — resolves checkpoint "
                        "to checkpoints/<run_name>/<run_name>.ckpt automatically. "
                        "Use this instead of --checkpoint for named runs.")
    p.add_argument("--checkpoint", default=None,
                   help="Explicit path to the .ckpt file. "
                        "Not needed when --run_name is given.")
    p.add_argument("--db_path", default="./data/chembl_ir_raman.lmdb",
                   help="Path to the LMDB file (default: ./data/chembl_ir_raman.lmdb)")
    p.add_argument("--data_root", default="./data",
                   help="Root dir for the PyG processed cache (default: ./data)")
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--test_ratio", type=float, default=0.1)
    p.add_argument("--split", choices=["train", "val", "test", "all"],
                   default="test",
                   help="Which split to evaluate on (default: test)")
    p.add_argument("--batch_size", type=int, default=64,
                   help="Inference batch size (default: 64; reduce on small GPUs)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output", default=None,
                   help="Output JSON path (auto-named next to checkpoint if omitted)")
    return p.parse_args()


def main():
    args = parse_args()

    # Resolve checkpoint path
    if args.run_name and args.checkpoint:
        raise SystemExit("Error: provide --run_name OR --checkpoint, not both.")
    if args.run_name:
        args.checkpoint = os.path.join(
            "checkpoints", args.run_name, f"{args.run_name}.ckpt"
        )
    if not args.checkpoint:
        raise SystemExit("Error: one of --run_name or --checkpoint is required.")

    device = torch.device(args.device)

    # ── Load dataset ─────────────────────────────────────────────────────
    print(f"Loading dataset from: {args.db_path}")
    dataset = LmdbQM9Dataset(
        root=args.data_root,
        db_path=args.db_path,
        transform=True,
    )
    train_data, val_data, test_data = get_dataset_splits(
        dataset,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
    )
    split_map = {"train": train_data, "val": val_data, "test": test_data, "all": dataset}
    eval_data = split_map[args.split]
    print(f"Split '{args.split}': {len(eval_data):,} molecules")

    loader = DataLoader(eval_data, batch_size=args.batch_size, shuffle=False)

    # ── Load model ───────────────────────────────────────────────────────
    print(f"Loading checkpoint: {args.checkpoint}")
    model = VibraCLIP.load_from_checkpoint(args.checkpoint, map_location="cpu")
    model.to(device)

    # ── Extract embeddings ───────────────────────────────────────────────
    graph_emb, ir_emb, raman_emb = extract_embeddings(model, loader, device)
    N = graph_emb.shape[0]
    D = graph_emb.shape[1]
    print(f"Embeddings: {N:,} molecules, dim={D}")

    # ── Compute retrieval metrics ────────────────────────────────────────
    print("\nComputing retrieval metrics...")

    print("\n[1] Graph ↔ IR")
    ir_metrics = _bidir_metrics(graph_emb, ir_emb)
    print(_fmt(ir_metrics))

    print("\n[2] Graph ↔ Raman")
    raman_metrics = _bidir_metrics(graph_emb, raman_emb)
    print(_fmt(raman_metrics))

    # Combined: geometric mean of three pairwise cosine similarities
    # (same as the RetrievalAccIRRaman callback)
    print("\n[3] Graph ↔ IR+Raman combined (geometric mean)")
    sim_g_ir = torch.matmul(graph_emb, ir_emb.T)     # (N, N)
    sim_g_ram = torch.matmul(graph_emb, raman_emb.T) # (N, N)
    sim_ir_ram = torch.matmul(ir_emb, raman_emb.T)   # (N, N)
    # Clamp to avoid cube root of negative (can happen early in training)
    combined = torch.sign(sim_g_ir * sim_g_ram * sim_ir_ram) * \
               (sim_g_ir.abs() * sim_g_ram.abs() * sim_ir_ram.abs()).pow(1/3)
    del sim_g_ir, sim_g_ram, sim_ir_ram

    # For combined, "graph" side queries combined similarity column
    # mol→spec: given graph, retrieve by combined score (IR+Raman side)
    # We treat it as: graph_emb as query, combined as library proxy
    # In practice: compute Recall@K from combined similarity matrix directly
    N_ = combined.shape[0]
    labels = torch.arange(N_)
    comb_metrics = {}
    for k in [1, 5, 10]:
        _, topk = combined.topk(min(k, N_), dim=1)
        hits = (topk == labels.unsqueeze(1)).any(dim=1).float().mean().item()
        comb_metrics[f"mol2spec_R@{k}"] = hits
        # spec→mol (transpose)
        _, topk_t = combined.T.topk(min(k, N_), dim=1)
        hits_t = (topk_t == labels.unsqueeze(1)).any(dim=1).float().mean().item()
        comb_metrics[f"spec2mol_R@{k}"] = hits_t
        comb_metrics[f"avg_R@{k}"] = 0.5 * (hits + hits_t)

    true_sims = combined[labels, labels]
    ranks_m2s = (combined >= true_sims.unsqueeze(1)).sum(dim=1)
    ranks_s2m = (combined.T >= true_sims.unsqueeze(1)).sum(dim=1)
    comb_metrics["mol2spec_MRR"] = (1.0 / ranks_m2s.float()).mean().item()
    comb_metrics["spec2mol_MRR"] = (1.0 / ranks_s2m.float()).mean().item()
    comb_metrics["avg_MRR"] = 0.5 * (comb_metrics["mol2spec_MRR"] + comb_metrics["spec2mol_MRR"])
    print(_fmt(comb_metrics))

    # ── Save ─────────────────────────────────────────────────────────────
    results = {
        "meta": {
            "checkpoint": args.checkpoint,
            "db_path": args.db_path,
            "split": args.split,
            "n_molecules": N,
            "embed_dim": D,
        },
        "graph_ir": ir_metrics,
        "graph_raman": raman_metrics,
        "graph_ir_raman_combined": comb_metrics,
    }

    if args.output:
        out_path = args.output
    else:
        ckpt_dir = os.path.dirname(args.checkpoint)
        ckpt_stem = os.path.splitext(os.path.basename(args.checkpoint))[0]
        out_path = os.path.join(ckpt_dir, f"eval_{args.split}_{ckpt_stem}.json")

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {out_path}")


if __name__ == "__main__":
    main()
