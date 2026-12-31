import json, sys, torch
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, r"D:\miniDiffusion-ZH\v4")
from build_v11_1_tok_and_bin import encode_text
from eval_0042b_r01 import gen_text
from train_v10_lm_24m import PureCausalLM24M

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tok12 = json.loads(Path(r"D:\miniDiffusion-ZH\corpus_v11_1_bin\tokenizer_12k.json").read_text(encoding="utf-8"))
tok2id = {t: i for i, t in enumerate(tok12)}
enc_fn = lambda s: encode_text(s, tok2id)
ck = torch.load(r"D:\miniDiffusion-ZH\run_0049_1b\ckpt_C.pt", map_location=dev)
cfg = ck["cfg"]
m = PureCausalLM24M(vocab_size=len(tok12), d_model=cfg["d_model"], n_layers=cfg["n_layers"], n_heads=cfg["n_heads"], d_ff=cfg["d_ff"], max_seq_len=cfg["ctx"]).to(dev)
m.load_state_dict(ck["model"])
m.eval()

prompts = [
    ("Q1_dial", "“今天天气真好，我们去公园骑车吧！”小华笑着说。“", 0.8),
    ("Q2_dial", "“你最近数学考得怎么样？有没有觉得哪部分比较难？”“", 0.8),
    ("Q3_para", "在成长的道路上，每个人都会遇到意想不到的困难，", 0.8),
    ("Q4_2hop", "教室里，小枫把尺子借给了小竹。小竹又把尺子借给了小羽。尺子原来的主人是谁？", 0.0),
    ("Q5_kw", "朋友遇到困难时，我们应该", 0.8),
]
out = {}
for k, p, temp in prompts:
    if temp == 0.0:
        g = gen_text(m, p, enc_fn, tok12, dev, max_new=32, temperature=1e-5, top_p=1.0, seed=6000)
    else:
        g = gen_text(m, p, enc_fn, tok12, dev, max_new=72, temperature=temp, top_p=0.9, seed=6000)
    out[k] = {"prompt": p, "gen": g}
    print(f"[{k}] {g}")
Path(r"D:\miniDiffusion-ZH\run_0049_1b\arena_0049c.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
