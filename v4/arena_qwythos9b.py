import json, time
from pathlib import Path
from mlx_lm import load, generate

t0 = time.time()
qdir = str(Path.home() / "models/Qwythos-9B-v2-OptiQ-4bit")
model, tok = load(qdir)
print(f"Loaded Qwythos-9B in {time.time()-t0:.1f}s", flush=True)

prompts = [
    ("Q1_dial", "请紧接着自然接一句对话（不要重复开头，只写一句）：\n“今天天气真好，我们去公园骑车吧！”小华笑着说。"),
    ("Q2_dial", "请紧接着自然接一句对话（不要重复开头，只写一句）：\n“你最近数学考得怎么样？有没有觉得哪部分比较难？”"),
    ("Q3_para", "请紧接着自然续写一两句话（不要重复开头）：\n在成长的道路上，每个人都会遇到意想不到的困难，"),
    ("Q4_2hop", "请直接回答问题（一句话即可）：\n教室里，小枫把尺子借给了小竹。小竹又把尺子借给了小羽。尺子原来的主人是谁？"),
    ("Q5_kw", "请用「朋友」「困难」「帮助」写一两句简短连贯的中文。"),
]
out = {}
for k, q in prompts:
    try:
        cp = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except Exception:
        cp = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
    ans = generate(model, tok, prompt=cp, max_tokens=160, verbose=False).replace("\n", " ").strip()
    if "</think>" in ans:
        ans = ans.split("</think>")[-1].strip()
    out[k] = ans
    print(f"[Qwythos-9B {k}] {ans}", flush=True)

Path.home().joinpath("minimind_bench/arena_qwythos9b.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"[DONE] {time.time()-t0:.1f}s")
