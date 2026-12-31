import json, time
from pathlib import Path
from mlx_lm import load, generate

t0 = time.time()
qdir = str(Path.home() / "models/Qwythos-9B-v2-OptiQ-4bit")
model, tok = load(qdir)
print(f"Loaded Qwythos-9B in {time.time()-t0:.1f}s", flush=True)

prompts = [
    ("Q4_2hop", "请直接回答问题（一句话即可）：\n教室里，小枫把尺子借给了小竹。小竹又把尺子借给了小羽。尺子原来的主人是谁？"),
    ("Q3_para", "请紧接着自然续写一两句话（不要重复开头）：\n在成长的道路上，每个人都会遇到意想不到的困难，"),
    ("Q5_kw", "请用「朋友」「困难」「帮助」写一两句简短连贯的中文。"),
    ("C1", "请紧接着自然补出角色说的一句话（不要重复前情，只写引号里的回答）：\n周末早晨，阳光很好。小明和小华在楼下碰面。小明说：“今天天气真好，我们去公园骑车吧！”小华笑着回答：“"),
    ("C2", "请紧接着自然补出角色说的一句话（不要重复前情，只写引号里的回答）：\n放学后，小红和小明一起走在回家的路上。小红问小明：“你最近数学考得怎么样？有没有觉得哪部分比较难？”小明想了想，说：“"),
    ("C3", "请紧接着自然补出角色说的一句话（不要重复前情，只写引号里的回答）：\n下雨天，小森没有带伞。佩佩把自己的折伞借给了他。第二天早上，小森把伞还给佩佩，说：“谢谢你昨天把伞借给我，要不然我肯定淋湿了！”佩佩笑着说：“"),
]

out = {}
for k, q in prompts:
    t1 = time.time()
    try:
        cp = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, enable_thinking=True)
    except Exception:
        cp = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
    raw = generate(model, tok, prompt=cp, max_tokens=2048, verbose=False)
    dt = time.time() - t1
    if "</think>" in raw:
        think_part, final_part = raw.split("</think>", 1)
        think_part = think_part.replace("<think>", "").strip()
        final_part = final_part.replace("\n", " ").strip()
    else:
        think_part = ""
        final_part = raw.replace("\n", " ").strip()
    n_think_tok = len(tok.encode(think_part)) if think_part else 0
    n_final_tok = len(tok.encode(final_part)) if final_part else 0
    out[k] = {
        "prompt": q,
        "think_chars": len(think_part),
        "think_tokens": n_think_tok,
        "final_tokens": n_final_tok,
        "elapsed_s": round(dt, 2),
        "think": think_part,
        "final": final_part,
        "raw": raw,
    }
    print(f"[{k}] {dt:.1f}s | think_tok={n_think_tok} | final_tok={n_final_tok} | final={final_part}", flush=True)

Path.home().joinpath("minimind_bench/arena_qwythos9b_think.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(f"[DONE] total={time.time()-t0:.1f}s")
