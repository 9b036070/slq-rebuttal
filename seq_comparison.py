import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.loading import load_model, get_tokenizer
from src.data.loading import get_data

MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"
HF_TOKEN = "<secret>"
GROUP_SIZE = 128
TOP_K = 10
N_SEQ = 32
SEQ_LEN = 2048
BATCH = 2
BITS_LIST = [4, 5, 6, 7, 8]
SEED = 42
LOW_BIN = (0.42, 0.55)


def rtn_asym(W, bits, group_size):
    k = 2 ** bits - 1
    out = torch.empty_like(W)
    for i in range(0, W.shape[1], group_size):
        g = W[:, i:i+group_size]
        xmin, xmax = g.amin(1, keepdim=True), g.amax(1, keepdim=True)
        bad = (xmax == xmin)
        xmin = torch.where(bad, torch.full_like(xmin, -1.0), xmin)
        xmax = torch.where(bad, torch.full_like(xmax,  1.0), xmax)
        scale = (xmax - xmin) / k
        zero  = torch.round(-xmin / scale)
        q = torch.clamp(torch.round(g / scale + zero), 0, k)
        out[:, i:i+group_size] = scale * (q - zero)
    return out


def rtn_sym(W, bits, group_size):
    k = 2 ** bits - 1
    out = torch.empty_like(W)
    for i in range(0, W.shape[1], group_size):
        g = W[:, i:i+group_size]
        M = g.abs().amax(1, keepdim=True).clamp_min(1e-8)
        scale = (2 * M) / k
        zero = torch.full_like(M, (k + 1) / 2)
        q = torch.clamp(torch.round(g / scale + zero), 0, k)
        out[:, i:i+group_size] = scale * (q - zero)
    return out


def rtn_seq(W, bits, group_size):
    k = 2 ** bits
    eps = 1e-2
    out = torch.empty_like(W)
    for i in range(0, W.shape[1], group_size):
        g = W[:, i:i+group_size]
        delta = g.abs().amax(1, keepdim=True).clamp_min(1e-8)
        wn = (g / delta).clamp(-1 + eps, 1 - eps)
        q = torch.round((k / 2) * wn - 0.5) + 0.5
        out[:, i:i+group_size] = (delta / (k / 2)) * q
    return out


GRID_FNS = {"asym": rtn_asym, "sym": rtn_sym, "seq": rtn_seq}


def linear_layers(model):
    return [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear)]


def snapshot(model):
    return {n: m.weight.data.clone() for n, m in linear_layers(model)}


def restore(model, orig):
    for n, m in linear_layers(model):
        if n in orig:
            m.weight.data = orig[n].clone()


def apply_grid(model, bits, grid, group_size):
    fn = GRID_FNS[grid]
    for _, m in linear_layers(model):
        with torch.no_grad():
            W = m.weight.data.float()
            m.weight.data = fn(W, bits, group_size).to(m.weight.dtype)


@torch.no_grad()
def forward_collect(model, data, batch_size, bf16_topk_idx=None):
    dev = next(model.parameters()).device
    N = data.shape[0]
    all_top1, all_vals, all_idx, all_pbf = [], [], [], []
    for s in range(0, N, batch_size):
        x = data[s:s+batch_size].to(dev)
        logits = model(x).logits.float()
        topk = torch.topk(logits, k=TOP_K, dim=-1)
        all_top1.append(logits.argmax(dim=-1).cpu())
        all_vals.append(topk.values.cpu())
        all_idx.append(topk.indices.cpu())
        if bf16_topk_idx is not None:
            bf_idx_b = bf16_topk_idx[s:s+x.shape[0]].to(dev)
            logits_at_bf = logits.gather(-1, bf_idx_b)
            all_pbf.append(F.softmax(logits_at_bf, dim=-1).cpu())
        del logits
    top1 = torch.cat(all_top1, dim=0)
    vals = torch.cat(all_vals, dim=0)
    idx  = torch.cat(all_idx,  dim=0)
    p_at_bf = torch.cat(all_pbf, dim=0) if bf16_topk_idx is not None else None
    return top1, vals, idx, p_at_bf


def entropy_margin_from_topk(topk_vals):
    probs = F.softmax(topk_vals.float(), dim=-1)
    ent = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1)
    mar = probs[..., 0] - probs[..., 1]
    return ent, mar


def ear_from_probs(p_bf, q_at_bf):
    return torch.minimum(p_bf.clamp_min(1e-12), q_at_bf.clamp_min(1e-12)).sum(dim=-1).mean().item()


def main():
    import os
    os.environ["HF_TOKEN"] = HF_TOKEN
    os.environ["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN

    print(f"[load] {MODEL_ID}")
    model = load_model(MODEL_ID)
    tok = get_tokenizer(MODEL_ID)

    print(f"[data] fineweb_edu {N_SEQ}×{SEQ_LEN}")
    data = torch.cat(
        get_data("fineweb_edu", N_SEQ * SEQ_LEN, SEQ_LEN, tok, train=True, seed=SEED),
        dim=0,
    )[:N_SEQ]

    print("[bf16] forward")
    bf_top1, bf_vals, bf_idx, _ = forward_collect(model, data, BATCH)
    bf_ent, bf_margin = entropy_margin_from_topk(bf_vals)
    _, _, _, bf_p_at_bf = forward_collect(model, data, BATCH, bf16_topk_idx=bf_idx)
    ear_self = ear_from_probs(bf_p_at_bf, bf_p_at_bf)
    assert ear_self > 0.9999, f"BF16 self EAR={ear_self} (should be 1.0)"
    print(f"[sanity] BF16 self EAR={ear_self:.6f}  OK")

    orig = snapshot(model)
    low_mask = (bf_ent >= LOW_BIN[0]) & (bf_ent < LOW_BIN[1])

    ear_table = {b: {} for b in BITS_LIST}
    flip4 = {}

    for bits in BITS_LIST:
        for grid in ["asym", "sym", "seq"]:
            restore(model, orig)
            apply_grid(model, bits, grid, GROUP_SIZE)
            q_top1, _, _, q_p_at_bf = forward_collect(
                model, data, BATCH, bf16_topk_idx=bf_idx
            )
            ear_table[bits][grid] = ear_from_probs(bf_p_at_bf, q_p_at_bf)
            if bits == 4:
                flip = (q_top1 != bf_top1)
                flip4[grid] = {
                    "low_bin": flip[low_mask].float().mean().item(),
                    "overall": flip.float().mean().item(),
                    "mad":     bf_margin[flip].mean().item() if flip.any() else float("nan"),
                }

    restore(model, orig)

    print()
    print("EAR comparison (Llama-3.1-8B-Instruct, RTN, g128):")
    print()
    print("| bits | asym | sym | SEQ |")
    print("|------|------|------|------|")
    for bits in BITS_LIST:
        row = ear_table[bits]
        print(f"| {bits} | {row['asym']:.3f} | {row['sym']:.3f} | {row['seq']:.3f} |")

    print()
    print("4-bit decision-flip analysis:")
    print()
    print("| | asym | sym | SEQ |")
    print("|---|------|------|------|")
    print(f"| flip rate, most confident bin ({LOW_BIN[0]:.2f}-{LOW_BIN[1]:.2f} nats) "
          f"| {100*flip4['asym']['low_bin']:.1f}% "
          f"| {100*flip4['sym']['low_bin']:.1f}% "
          f"| {100*flip4['seq']['low_bin']:.1f}% |")
    print(f"| flip rate, overall"
          f"| {100*flip4['asym']['overall']:.1f}% "
          f"| {100*flip4['sym']['overall']:.1f}% "
          f"| {100*flip4['seq']['overall']:.1f}% |")
    print(f"| margin at disagreement"
          f"| {flip4['asym']['mad']:.3f} "
          f"| {flip4['sym']['mad']:.3f} "
          f"| {flip4['seq']['mad']:.3f} |")


if __name__ == "__main__":
    main()
