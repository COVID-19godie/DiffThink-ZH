"""Round 0028-B: 24M Pure Causal Decoder LM Pretraining (RoPE + Pre-RMSNorm + SDPA + BF16).

100% pure self-trained from scratch. Exact Astra 0028 spec:
- 6L x 512, 8H (head_dim=64), d_ff=2048, GELU, Pre-RMSNorm, RoPE (theta=10000),
  weight-tied tok_emb/lm_head (vocab=10,000), bias=False, dropout=0.0, causal SDPA.
- Total params: 24,001,024.
- Reads uint16 little-endian train.bin/val.bin via NumPy memmap (zero re-tokenization!).
- Document-boundary-safe windows (129 tokens inside a doc -> 128 in / 128 tgt, PAD masked).
- Effective batch 64 (micro_batch=32 x grad_accum=2 = 8,192 tokens/step).
- BF16 + fused AdamW (lr=6e-4 -> 6e-5, warmup=500, wd=0.1, grad_clip=1.0).
- Supports --resume and runs short throughput benchmark at step 250.
- At completion, generates 100 unconditional + 100 heldout prefix continuations
  (T=0.8, top_p=0.9, NO repetition penalty, NO banned phrases!) for honest blind eval!
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import shutil
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PAD_ID, UNK_ID, BOS_ID, EOS_ID, NL_ID = 0, 1, 2, 3, 4


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.float() * norm).type_as(x) * self.weight


def build_rope_cache(seq_len: int, head_dim: int, theta: float = 10000.0, device=None) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    pos = torch.arange(seq_len, device=device).float()
    angles = torch.outer(pos, freqs)  # [T, D/2]
    cos = torch.cos(angles).unsqueeze(0).unsqueeze(0)  # [1, 1, T, D/2]
    sin = torch.sin(angles).unsqueeze(0).unsqueeze(0)
    return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D]
    x1, x2 = x[..., ::2], x[..., 1::2]
    c = cos[:, :, : x.shape[2], :].to(x.dtype)
    s = sin[:, :, : x.shape[2], :].to(x.dtype)
    out = torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)
    return out.flatten(-2)


class CausalSelfAttn(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out_proj(y.transpose(1, 2).contiguous().view(B, T, C))


class LMBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = CausalSelfAttn(d_model, n_heads)
        self.norm2 = RMSNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff, bias=False)
        self.fc2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.fc2(F.gelu(self.fc1(self.norm2(x))))
        return x


class PureCausalLM24M(nn.Module):
    def __init__(
        self,
        vocab_size: int = 10000,
        d_model: int = 512,
        n_layers: int = 6,
        n_heads: int = 8,
        d_ff: int = 2048,
        max_seq_len: int = 256,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.head_dim = d_model // n_heads
        self.max_seq_len = max_seq_len

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([LMBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

        cos, sin = build_rope_cache(max_seq_len, self.head_dim)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(idx)
        for blk in self.blocks:
            x = blk(x, self.rope_cos, self.rope_sin)
        return self.lm_head(self.norm_f(x))

    @torch.no_grad()
    def sample(
        self,
        prompts: list[list[int]],
        max_new: int = 96,
        temperature: float = 0.8,
        top_p: float = 0.9,
        device: torch.device = torch.device("cpu"),
    ) -> list[list[int]]:
        outs = []
        for p in prompts:
            seq = torch.tensor([p], dtype=torch.long, device=device)
            for _ in range(max_new):
                inp = seq[:, -self.max_seq_len :]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    logits = self.forward(inp)[:, -1, :].float()
                logits[0, PAD_ID] = -1e9
                logits[0, BOS_ID] = -1e9
                if temperature <= 0:
                    nxt = int(logits.argmax(dim=-1).item())
                else:
                    probs = F.softmax(logits / temperature, dim=-1)
                    sorted_p, sorted_i = torch.sort(probs, descending=True)
                    cdf = torch.cumsum(sorted_p, dim=-1)
                    mask = (cdf - sorted_p) > top_p
                    sorted_p[mask] = 0.0
                    sorted_p = sorted_p / sorted_p.sum().clamp(min=1e-9)
                    pick = torch.multinomial(sorted_p, 1)
                    nxt = int(sorted_i.gather(-1, pick).item())
                if nxt == EOS_ID:
                    break
                seq = torch.cat([seq, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
            outs.append(seq[0, len(p) :].tolist())
        return outs


def decode_ids(ids: list[int], id2tok: list[str]) -> str:
    out = []
    for i in ids:
        if i == EOS_ID:
            break
        if i == NL_ID:
            out.append("\n")
        elif i in (PAD_ID, BOS_ID):
            continue
        elif 0 <= i < len(id2tok):
            out.append(id2tok[i])
    return "".join(out)


def encode_prefix(text: str, tok2id: dict[str, int], max_word_len: int = 4) -> list[int]:
    ids = [BOS_ID]
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch == "\n":
            ids.append(NL_ID)
            i += 1
            continue
        matched = None
        if "\u4e00" <= ch <= "\u9fff":
            for L in range(min(max_word_len, n - i), 1, -1):
                tid = tok2id.get(text[i : i + L])
                if tid is not None:
                    matched = tid
                    i += L
                    break
        if matched is not None:
            ids.append(matched)
        else:
            ids.append(tok2id.get(ch, UNK_ID))
            i += 1
    return ids


def char_rep3(text: str) -> float:
    clean = text.replace("\n", "")
    if len(clean) < 6:
        return 0.0
    gs = [clean[i : i + 3] for i in range(len(clean) - 2)]
    c = Counter(gs)
    return sum(v - 1 for v in c.values() if v > 1) / max(1, len(gs))


def sample_doc_batch(tokens_mm: np.memmap, offsets: np.ndarray, bs: int, seq_len: int, rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    n_docs = len(offsets) - 1
    x = np.full((bs, seq_len), PAD_ID, dtype=np.int64)
    y = np.full((bs, seq_len), PAD_ID, dtype=np.int64)
    for b in range(bs):
        d = int(rng.integers(0, n_docs))
        s0, s1 = int(offsets[d]), int(offsets[d + 1])
        dlen = s1 - s0
        if dlen <= 2:
            continue
        if dlen > seq_len + 1:
            start = int(rng.integers(s0, s1 - (seq_len + 1)))
            chunk = tokens_mm[start : start + seq_len + 1]
            x[b] = chunk[:-1]
            y[b] = chunk[1:]
        else:
            chunk = tokens_mm[s0:s1]
            L = len(chunk) - 1
            x[b, :L] = chunk[:-1]
            y[b, :L] = chunk[1:]
    return torch.from_numpy(x), torch.from_numpy(y)


def safe_save(obj, path: Path, min_free_gb: float = 1.8) -> bool:
    if shutil.disk_usage(path.parent).free / (1024**3) < min_free_gb:
        print(f"[WARN] Low disk space, skipping save {path.name}")
        return False
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--target-tokens", type=int, default=100_000_000)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--micro-batch", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--min-lr", type=float, default=6e-5)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--val-every", type=int, default=1000)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=20261230)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)

    id2tok = json.loads((args.data / "tokenizer.json").read_text(encoding="utf-8"))
    tok2id = {t: i for i, t in enumerate(id2tok)}
    vocab_size = len(id2tok)

    tr_bin = np.memmap(args.data / "train.bin", dtype="<u2", mode="r")
    tr_idx = np.fromfile(args.data / "train.idx", dtype="<u8")
    va_bin = np.memmap(args.data / "val.bin", dtype="<u2", mode="r")
    va_idx = np.fromfile(args.data / "val.idx", dtype="<u8")

    tokens_per_step = args.micro_batch * args.grad_accum * args.seq_len
    total_steps = args.target_tokens // tokens_per_step
    print(f"[INFO] 0028-B PureCausalLM24M vocab={vocab_size} train_tokens={len(tr_bin):,} val_tokens={len(va_bin):,} total_steps={total_steps} ({args.target_tokens/1e6:.1f}M tok)")

    model = PureCausalLM24M(vocab_size=vocab_size, d_model=512, n_layers=6, n_heads=8, d_ff=2048, max_seq_len=256).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[INFO] params={n_params:,} ({n_params/1e6:.2f}M) device={device}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1, fused=(device.type == "cuda"))
    start_step = 1
    best_val_ce = float("inf")
    last_ckpt = args.out / "ckpt_lm_last.pt"
    if args.resume and last_ckpt.exists():
        ck = torch.load(last_ckpt, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_step = ck["step"] + 1
        best_val_ce = ck.get("best_val_ce", float("inf"))
        print(f"[RESUME] from step={start_step} best_val_ce={best_val_ce:.4f}")

    def eval_val(n_batches: int = 32) -> float:
        model.eval()
        tot_loss, tot_tok = 0.0, 0
        vrng = np.random.default_rng(12345)
        with torch.no_grad():
            for _ in range(n_batches):
                xb, yb = sample_doc_batch(va_bin, va_idx, args.micro_batch, args.seq_len, vrng)
                xb, yb = xb.to(device), yb.to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    logits = model(xb)
                    loss = F.cross_entropy(logits.reshape(-1, vocab_size), yb.reshape(-1), ignore_index=PAD_ID, reduction="sum")
                tot_loss += float(loss.item())
                tot_tok += int((yb != PAD_ID).sum().item())
        model.train()
        return tot_loss / max(1, tot_tok)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t_start = time.time()
    t_bench0 = None
    curve = []
    model.train()

    for step in range(start_step, total_steps + 1):
        if step <= args.warmup_steps:
            cur_lr = args.lr * (step / args.warmup_steps)
        else:
            prog = (step - args.warmup_steps) / max(1, total_steps - args.warmup_steps)
            cur_lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for _ in range(args.grad_accum):
            xb, yb = sample_doc_batch(tr_bin, tr_idx, args.micro_batch, args.seq_len, rng)
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(xb)
                loss = F.cross_entropy(logits.reshape(-1, vocab_size), yb.reshape(-1), ignore_index=PAD_ID) / args.grad_accum
            loss.backward()
            loss_acc += float(loss.item())

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step == 50:
            t_bench0 = time.time()
        if step == 250 and t_bench0 is not None:
            dt = time.time() - t_bench0
            tps = (200 * tokens_per_step) / max(1e-3, dt)
            peak_g = torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0
            print(f"[BENCH] 200 steps in {dt:.1f}s -> {tps:,.0f} tok/s | peak_vram={peak_g:.2f} GiB | est_total={args.target_tokens/max(1,tps)/60:.1f} min")

        if step == 1 or step % args.val_every == 0 or step == total_steps:
            vce = eval_val(32)
            vppl = math.exp(min(20.0, vce))
            elapsed_m = (time.time() - t_start) / 60.0
            if vce < best_val_ce:
                best_val_ce = vce
                safe_save({"model": model.state_dict(), "step": step, "val_ce": vce}, args.out / "ckpt_lm_best.pt")
            if step % 2000 == 0 or step == total_steps:
                safe_save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "best_val_ce": best_val_ce}, last_ckpt)
            curve.append({"step": step, "tokens_M": round(step * tokens_per_step / 1e6, 2), "train_ce": round(loss_acc, 4), "val_ce": round(vce, 4), "val_ppl": round(vppl, 2)})
            status = {"step": step, "total_steps": total_steps, "tokens_M": round(step * tokens_per_step / 1e6, 2), "train_ce": round(loss_acc, 4), "val_ce": round(vce, 4), "best_val_ce": round(best_val_ce, 4), "elapsed_min": round(elapsed_m, 1)}
            (args.out / "status.json").write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"[LM] step={step}/{total_steps} ({step*tokens_per_step/1e6:.1f}M) train_ce={loss_acc:.4f} val_ce={vce:.4f} ppl={vppl:.2f} best={best_val_ce:.4f} lr={cur_lr:.2e} t={elapsed_m:.1f}m")

    # -------- 0028-C: Pure LM Blind Eval (100 uncond + 100 continuation, T=0.8, top_p=0.9) --------
    ck_best = torch.load(args.out / "ckpt_lm_best.pt", map_location=device)
    model.load_state_dict(ck_best["model"])
    model.eval()
    torch.manual_seed(20261230)

    uncond_prompts = [[BOS_ID] for _ in range(100)]
    uncond_ids = model.sample(uncond_prompts, max_new=80, temperature=0.8, top_p=0.9, device=device)
    uncond_txts = [decode_ids(s, id2tok) for s in uncond_ids]

    heldout = [json.loads(line) for line in (args.data / "heldout_prompts.jsonl").open("r", encoding="utf-8")][:100]
    cont_prompts = [encode_prefix(h["prefix"], tok2id) for h in heldout]
    cont_ids = model.sample(cont_prompts, max_new=80, temperature=0.8, top_p=0.9, device=device)
    cont_txts = [decode_ids(s, id2tok) for s in cont_ids]

    avg_rep3_u = sum(char_rep3(t) for t in uncond_txts) / max(1, len(uncond_txts))
    avg_rep3_c = sum(char_rep3(t) for t in cont_txts) / max(1, len(cont_txts))
    uniq_u = len(set(uncond_txts))

    eval_out = {
        "params": n_params,
        "total_steps": total_steps,
        "total_tokens": total_steps * tokens_per_step,
        "best_val_ce": round(best_val_ce, 4),
        "best_val_ppl": round(math.exp(min(20.0, best_val_ce)), 2),
        "elapsed_min": round((time.time() - t_start) / 60.0, 1),
        "avg_rep3_uncond": round(avg_rep3_u, 4),
        "avg_rep3_cont": round(avg_rep3_c, 4),
        "unique_uncond_of_100": uniq_u,
        "curve": curve,
        "uncond_samples_100": uncond_txts,
        "cont_samples_100": [{"prefix": heldout[i]["prefix"], "cont": cont_txts[i]} for i in range(len(heldout))],
    }
    (args.out / "report_0028.json").write_text(json.dumps(eval_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] best_val_ce={best_val_ce:.4f} ppl={math.exp(min(20.0, best_val_ce)):.2f} rep3_u={avg_rep3_u:.4f} rep3_c={avg_rep3_c:.4f} uniq_u={uniq_u}/100")


if __name__ == "__main__":
    main()
