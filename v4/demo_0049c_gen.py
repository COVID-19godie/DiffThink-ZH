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

para_prompts = [
    "周末下午，阳光洒在安静的图书馆里，",
    "在成长的道路上，每个人都会遇到意想不到的困难，",
]
dial_prompts = [
    "“今天天气真好，我们去公园骑车吧！”小华笑着说。“",
    "“谢谢你把伞借给我，要不然我肯定淋湿了。”“",
    "“你最近数学考得怎么样？有没有觉得哪部分比较难？”“",
]

out = {"paragraph": [], "dialogue": []}
for i, p in enumerate(para_prompts):
    g = gen_text(m, p, enc_fn, tok12, dev, max_new=110, temperature=0.8, top_p=0.9, seed=5000 + i)
    out["paragraph"].append({"prompt": p, "gen": g})
    print(f"[PARA {i+1}] {p}{g}")
for i, p in enumerate(dial_prompts):
    g = gen_text(m, p, enc_fn, tok12, dev, max_new=64, temperature=0.8, top_p=0.9, seed=5100 + i)
    out["dialogue"].append({"prompt": p, "gen": g})
    print(f"[DIAL {i+1}] {p}{g}")
Path(r"D:\miniDiffusion-ZH\run_0049_1b\demo_0049c_gen.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
