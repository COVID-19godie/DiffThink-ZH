"""Round 0050: Official CLUEWSC2020 dev (304 items) zero-shot PK for R11 checkpoints.

Strictly read-only evaluation (zero training, zero fine-tuning).
Standard WSC likelihood-substitution protocol (Trinh & Le 2018 / GPT-3):
  Replace span2 (pronoun) at span2_index with span1_text, then score:
    - cont_mean_lp: mean log P(tokens after span2 | prefix up to substituted span1)
    - cont_sum_lp : sum log P(tokens after span2 | prefix up to substituted span1)
  Reports BOTH:
    - pair_acc on exact minimal pairs (same text & span2_index, 1 true vs 1 false)
    - AUROC on all 304 dev items (threshold-free)
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from build_v11_1_tok_and_bin import BOS_ID, encode_text
from train_v10_lm_24m import PureCausalLM24M


def compute_auroc(labels: list[int], scores: list[float]) -> float:
    pos = [s for y, s in zip(labels, scores) if y == 1]
    neg = [s for y, s in zip(labels, scores) if y == 0]
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / max(1, len(pos) * len(neg))


@torch.no_grad()
def score_substitution(model, tok2id, text: str, s1_text: str, s2_idx: int, s2_text: str, device, ctx: int = 256) -> tuple[float, float]:
    prefix = text[:s2_idx] + s1_text
    suffix = text[s2_idx + len(s2_text):]
    if not suffix:
        suffix = "。"
    p_ids = encode_text(prefix, tok2id)[:-1]  # strip EOS
    full_ids = encode_text(prefix + suffix, tok2id)
    if len(full_ids) > ctx:
        # Keep suffix window anchored near substitution
        overflow = len(full_ids) - ctx
        full_ids = full_ids[overflow:]
        p_len = max(1, len(p_ids) - overflow)
    else:
        p_len = max(1, len(p_ids))
    inp = torch.tensor([full_ids[:-1]], dtype=torch.long, device=device)
    tgt = torch.tensor([full_ids[1:]], dtype=torch.long, device=device)
    logits = model(inp).float()
    lp = F.log_softmax(logits, dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)[0]
    start = min(len(lp) - 1, max(0, p_len - 1))
    seg = lp[start:]
    return float(seg.sum().item()), float(seg.mean().item())


def eval_model(ckpt_path: Path, dev_items: list[dict], tok2id, vocab_size: int, device) -> dict:
    ck = torch.load(ckpt_path, map_location=device)
    cfg = ck["cfg"]
    model = PureCausalLM24M(
        vocab_size=vocab_size, d_model=cfg["d_model"], n_layers=cfg["n_layers"],
        n_heads=cfg["n_heads"], d_ff=cfg["d_ff"], max_seq_len=cfg["ctx"],
    ).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    labels, sums, means = [], [], []
    groups = defaultdict(list)
    for it in dev_items:
        t = it["target"]
        lbl = 1 if it["label"] == "true" else 0
        s_lp, m_lp = score_substitution(model, tok2id, it["text"], t["span1_text"], int(t["span2_index"]), t["span2_text"], device, ctx=cfg["ctx"])
        labels.append(lbl)
        sums.append(s_lp)
        means.append(m_lp)
        groups[(it["text"], int(t["span2_index"]))].append((lbl, s_lp, m_lp))

    pair_tot = pair_ok_sum = pair_ok_mean = 0
    for k, lst in groups.items():
        pos = [x for x in lst if x[0] == 1]
        neg = [x for x in lst if x[0] == 0]
        if pos and neg:
            for p in pos:
                for n in neg:
                    pair_tot += 1
                    pair_ok_sum += int(p[1] > n[1])
                    pair_ok_mean += int(p[2] > n[2])

    return {
        "ckpt": ckpt_path.name,
        "n_dev": len(dev_items),
        "auroc_sum": round(compute_auroc(labels, sums), 4),
        "auroc_mean": round(compute_auroc(labels, means), 4),
        "pair_total": pair_tot,
        "pair_acc_sum": f"{pair_ok_sum}/{pair_tot} ({100*pair_ok_sum/max(1,pair_tot):.1f}%)",
        "pair_acc_mean": f"{pair_ok_mean}/{pair_tot} ({100*pair_ok_mean/max(1,pair_tot):.1f}%)",
    }


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok12 = json.loads(Path(r"D:\miniDiffusion-ZH\corpus_v11_1_bin\tokenizer_12k.json").read_text(encoding="utf-8"))
    tok2id = {t: i for i, t in enumerate(tok12)}
    dev_items = [json.loads(l) for l in Path(r"D:\miniDiffusion-ZH\cluewsc_dev.json").open("r", encoding="utf-8") if l.strip()]

    candidates = [
        ("R11_1B_bare", Path(r"D:\miniDiffusion-ZH\run_0048_r11_1b\ckpt_best.pt")),
        ("0049_B1", Path(r"D:\miniDiffusion-ZH\run_0049_1b\ckpt_B1.pt")),
        ("0049_A", Path(r"D:\miniDiffusion-ZH\run_0049_1b\ckpt_A.pt")),
        ("0049_C", Path(r"D:\miniDiffusion-ZH\run_0049_1b\ckpt_C.pt")),
        ("R11_300M_bare", Path(r"D:\miniDiffusion-ZH\run_0048_r11_600m\init_r11_300m.pt")),
    ]
    results = {}
    for name, p in candidates:
        if not p.exists():
            continue
        r = eval_model(p, dev_items, tok2id, len(tok12), device)
        results[name] = r
        print(f"[{name}] {r}", flush=True)

    out = {"benchmark": "CLUEWSC2020_dev", "n_items": len(dev_items), "results": results, "elapsed_s": round(time.time() - t0, 1)}
    Path(r"D:\miniDiffusion-ZH\report_cluewsc_r11.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] {out['elapsed_s']}s")


if __name__ == "__main__":
    main()
