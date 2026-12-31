"""Round 0050: Official CLUEWSC2020 dev (304 items) zero-shot PK for gongjy/MiniMind2 (104M, fp32)."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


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
def score_substitution(model, tok, text: str, s1_text: str, s2_idx: int, s2_text: str, device, add_bos: bool = True) -> tuple[float, float]:
    prefix = text[:s2_idx] + s1_text
    suffix = text[s2_idx + len(s2_text):]
    if not suffix:
        suffix = "。"
    bos = [tok.bos_token_id] if (add_bos and tok.bos_token_id is not None) else []
    p_ids = bos + tok.encode(prefix, add_special_tokens=False)
    full_ids = bos + tok.encode(prefix + suffix, add_special_tokens=False)
    if len(full_ids) <= len(p_ids):
        full_ids = p_ids + tok.encode(suffix, add_special_tokens=False)
    inp = torch.tensor([full_ids[:-1]], dtype=torch.long, device=device)
    tgt = torch.tensor([full_ids[1:]], dtype=torch.long, device=device)
    logits = model(inp).logits.float()
    lp = F.log_softmax(logits, dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)[0]
    start = min(len(lp) - 1, max(0, len(p_ids) - 1))
    seg = lp[start:]
    return float(seg.sum().item()), float(seg.mean().item())


def main():
    t0 = time.time()
    mdir = Path.home() / "minimind_bench/MiniMind2"
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(str(mdir))
    model = AutoModelForCausalLM.from_pretrained(str(mdir), dtype=torch.float32).to(device)
    model.eval()
    dev_items = [json.loads(l) for l in (Path.home() / "minimind_bench/cluewsc_dev.json").open("r", encoding="utf-8") if l.strip()]

    labels, sums, means = [], [], []
    groups = defaultdict(list)
    for it in dev_items:
        t = it["target"]
        lbl = 1 if it["label"] == "true" else 0
        s_lp, m_lp = score_substitution(model, tok, it["text"], t["span1_text"], int(t["span2_index"]), t["span2_text"], device, add_bos=True)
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

    res = {
        "model": "gongjy/MiniMind2",
        "params": sum(p.numel() for p in model.parameters()),
        "dtype": "float32",
        "benchmark": "CLUEWSC2020_dev",
        "n_dev": len(dev_items),
        "auroc_sum": round(compute_auroc(labels, sums), 4),
        "auroc_mean": round(compute_auroc(labels, means), 4),
        "pair_total": pair_tot,
        "pair_acc_sum": f"{pair_ok_sum}/{pair_tot} ({100*pair_ok_sum/max(1,pair_tot):.1f}%)",
        "pair_acc_mean": f"{pair_ok_mean}/{pair_tot} ({100*pair_ok_mean/max(1,pair_tot):.1f}%)",
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(json.dumps(res, ensure_ascii=False, indent=2))
    (Path.home() / "minimind_bench/report_cluewsc_mm2.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
