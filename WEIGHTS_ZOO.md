# DiffThink-ZH · 公开权重索引（Weights Zoo）

本文件为脱敏公开版（不含任何内部存储路径、IP 地址或密钥）。

---

## 一、推荐主力权重（65.85M / 12k 词表）

| 推荐用途 | 文件名 | 大小 | 关键实测指标 |
|---|---|---:|---|
| **综合推荐（`0049-C`）** | `0049_r11_1b_final/ckpt_C.pt` | `252M` | `unb=36/40 (90%)`, `mean_sum=+7.299`, `median_mmin=-2.317`, `lend=7/8`, `mod_nll=2.6439`, `S17–S20` 双 `4/4` |
| **双向全对最高（`0049-A`）** | `0049_r11_1b_final/ckpt_A.pt` | `252M` | `pair=17/40 (42.5%)`, `cross=14/16`, `lend=7/8`, `mod_nll=2.6498` |
| **干净 SFT 起点（`0049-B1`）** | `0049_r11_1b_final/ckpt_B1.pt` | `287M` | `pair=16/40`, `outcome=1/8`, `mod_nll=2.6366`, `rep3=5.03%`, `CLUEWSC=62.8%` |
| **最强预训练底座（`R11-1B`）** | `0048_r11_1b/ckpt_best.pt` | `252M` | `v11_val=3.4626 (ppl 31.90)`, `bare char_nll=2.5572`, `CLUEWSC auroc_mean=0.5289` |

---

## 二、最小加载代码（PyTorch）

```python
import json, torch
from pathlib import Path
from v4.train_v10_lm_24m import PureCausalLM24M
from v4.build_v11_1_tok_and_bin import encode_text

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tok12 = json.loads(Path("corpus_v11_1_bin/tokenizer_12k.json").read_text(encoding="utf-8"))

ck = torch.load("ckpt_C.pt", map_location=device)
cfg = ck["cfg"]  # d_model=768, n_layers=8, n_heads=12, d_ff=3072, ctx=256
model = PureCausalLM24M(
    vocab_size=len(tok12),
    d_model=cfg["d_model"], n_layers=cfg["n_layers"],
    n_heads=cfg["n_heads"], d_ff=cfg["d_ff"],
    max_seq_len=cfg["ctx"],
).to(device)
model.load_state_dict(ck["model"])
model.eval()
```

---

## 三、致谢

感谢 **`gongjy/MiniMind2`**、**`OpenCSG`**（`chinese-fineweb-edu-v2`）、**`BAAI`**（`CCI3-HQ`）以及 **`CLUEbenchmark`**（`CLUEWSC2020`）。
