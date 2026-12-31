import json, time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

prompts_chat = [
    ("C1", "请紧接着自然补出角色说的一句话（不要重复前情，只写引号里的回答）：\n周末早晨，阳光很好。小明和小华在楼下碰面。小明说：“今天天气真好，我们去公园骑车吧！”小华笑着回答：“"),
    ("C2", "请紧接着自然补出角色说的一句话（不要重复前情，只写引号里的回答）：\n放学后，小红和小明一起走在回家的路上。小红问小明：“你最近数学考得怎么样？有没有觉得哪部分比较难？”小明想了想，说：“"),
    ("C3", "请紧接着自然补出角色说的一句话（不要重复前情，只写引号里的回答）：\n下雨天，小森没有带伞。佩佩把自己的折伞借给了他。第二天早上，小森把伞还给佩佩，说：“谢谢你昨天把伞借给我，要不然我肯定淋湿了！”佩佩笑着说：“"),
]

# 1. MiniMind2 (104.03M, fp32)
t0 = time.time()
mdir = Path.home() / "minimind_bench/MiniMind2"
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
tok_m = AutoTokenizer.from_pretrained(str(mdir))
mod_m = AutoModelForCausalLM.from_pretrained(str(mdir), dtype=torch.float32).to(dev)
mod_m.eval()

mm_out = {}
for k, q in prompts_chat:
    cp = tok_m.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
    ids = tok_m.encode(cp, add_special_tokens=False)
    inp = torch.tensor([ids], dtype=torch.long, device=dev)
    attn = torch.ones_like(inp)
    with torch.no_grad():
        out = mod_m.generate(
            inp, attention_mask=attn, max_new_tokens=64, do_sample=False,
            pad_token_id=tok_m.eos_token_id, eos_token_id=tok_m.eos_token_id
        )
    ans = tok_m.decode(out[0, len(ids):].tolist(), skip_special_tokens=True).replace("\n", " ").strip()
    mm_out[k] = ans
    print(f"[MiniMind2 {k}] {ans}", flush=True)

del mod_m
if torch.backends.mps.is_available():
    torch.mps.empty_cache()

# 2. Qwythos-9B (9B, 4-bit, enable_thinking=False)
from mlx_lm import load, generate
qdir = str(Path.home() / "models/Qwythos-9B-v2-OptiQ-4bit")
mod_q, tok_q = load(qdir)
qw_out = {}
for k, q in prompts_chat:
    try:
        cp = tok_q.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except Exception:
        cp = tok_q.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
    ans = generate(mod_q, tok_q, prompt=cp, max_tokens=96, verbose=False).replace("\n", " ").strip()
    if "</think>" in ans:
        ans = ans.split("</think>")[-1].strip()
    qw_out[k] = ans
    print(f"[Qwythos-9B {k}] {ans}", flush=True)

res = {"minimind2": mm_out, "qwythos9b": qw_out}
Path.home().joinpath("minimind_bench/arena_dial_v2_macmini.json").write_text(
    json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(f"[DONE] {time.time()-t0:.1f}s")
