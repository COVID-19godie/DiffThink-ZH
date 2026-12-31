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
m = PureCausalLM24M(
    vocab_size=len(tok12),
    d_model=cfg["d_model"],
    n_layers=cfg["n_layers"],
    n_heads=cfg["n_heads"],
    d_ff=cfg["d_ff"],
    max_seq_len=cfg["ctx"],
).to(dev)
m.load_state_dict(ck["model"])
m.eval()

prompts = [
    ("C1", "周末早晨，阳光很好。小明和小华在楼下碰面。小明说：“今天天气真好，我们去公园骑车吧！”小华笑着回答：“"),
    ("C2", "放学后，小红和小明一起走在回家的路上。小红问小明：“你最近数学考得怎么样？有没有觉得哪部分比较难？”小明想了想，说：“"),
    ("C3", "下雨天，小森没有带伞。佩佩把自己的折伞借给了他。第二天早上，小森把伞还给佩佩，说：“谢谢你昨天把伞借给我，要不然我肯定淋湿了！”佩佩笑着说：“"),
]

out = {}
for k, p in prompts:
    g_det = gen_text(m, p, enc_fn, tok12, dev, max_new=48, temperature=1e-5, top_p=1.0, seed=6001)
    g_t08 = gen_text(m, p, enc_fn, tok12, dev, max_new=48, temperature=0.8, top_p=0.9, seed=6001)
    out[k] = {"prompt": p, "greedy": g_det, "t08": g_t08}
    print(f"[{k} greedy] {g_det}")
    print(f"[{k} t08]    {g_t08}")

Path(r"D:\miniDiffusion-ZH\run_0049_1b\arena_dial_v2_0049c.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
)
print("[DONE]")
