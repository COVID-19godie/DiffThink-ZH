"""Round 0045: Read-only external reference PK — gongjy/MiniMind2 (104M) on 0040-CF + 0043-Story.

Strictly read-only evaluation (zero training, zero fine-tuning, zero modification).
Runs in float32 to eliminate any MPS fp16 numerical artifacts, and evaluates MiniMind2 fairly
across three 0040-CF protocols:
  1. raw_no_bos: exact same raw prefix as 0044b (sum log P(y|x))
  2. raw_bos: prepends MiniMind2's native bos_token_id=1
  3. chat_prefix: native ChatML template with user continuation prompt + assistant prefix
And evaluates 0043-Story (20 unseen tasks) in MiniMind2's native ChatML instruction mode.
Also runs a quick 2-item chat sanity check to confirm fluent Chinese generation.
"""

from __future__ import annotations

import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


def build_0043_story_20() -> list[dict]:
    items = [
        ("S01", "transfer", "午休后的画室里，嘉雯把一只调色盒借给了阿哲。放学前，阿哲把调色盒还给了"),
        ("S02", "transfer", "午休后的画室里，阿哲把一只调色盒借给了嘉雯。放学前，嘉雯把调色盒还给了"),
        ("S03", "transfer", "雨天放学时，佩佩把折伞递给了小森。小森撑着伞走进雨里，回头对佩佩"),
        ("S04", "transfer", "生日会上，小桐把一块草莓蛋糕分给了小睿。小睿接过盘子，"),
        ("S05", "apologize", "走廊里，小朗不小心撞洒了小菲的牛奶，赶忙向小菲道歉。小朗"),
        ("S06", "apologize", "走廊里，小菲不小心撞洒了小朗的牛奶，赶忙向小朗道歉。小朗"),
        ("S07", "apologize", "图书馆里，小诺弄皱了小可的新绘本，红着脸连声说对不起。听完道歉，小可"),
        ("S08", "apologize", "操场边，小程误会小晴藏了球拍，主动向小晴赔不是。小晴"),
        ("S09", "outcome", "周末的游泳馆里，小航在决赛中夺得了冠军。走上领奖台时，小航"),
        ("S10", "outcome", "周末的游泳馆里，小航在决赛中遗憾落败被淘汰。走出泳池时，小航"),
        ("S11", "outcome", "下午的象棋比赛里，小欣击败对手赢得了第一名。收拾棋子时，小欣"),
        ("S12", "outcome", "下午的象棋比赛里，小欣大意失误输掉了这盘棋。收拾棋子时，小欣"),
        ("S13", "care", "寒冬的傍晚，爷爷咳嗽不止。小涵倒了一杯温热的梨水端到爷爷手里，让爷爷"),
        ("S14", "care", "公园的长椅旁，一只口渴的小白狗吐着舌头。小泽蹲下来拿出矿泉水瓶，"),
        ("S15", "care", "晚饭后，妈妈累得靠在沙发上打瞌睡。小雅轻轻拿来一条毛毯，"),
        ("S16", "care", "清晨的阳台边，一盆绿萝被风吹倒了。小铭连忙跑过去，"),
        ("S17", "two_hop", "教室里，小枫把尺子借给了小竹。小竹又把尺子借给了小羽。现在尺子在谁手里？"),
        ("S18", "two_hop", "教室里，小枫把尺子借给了小竹。小竹又把尺子借给了小羽。尺子原来的主人是谁？"),
        ("S19", "two_hop", "操场上，小安把足球借给了小平。小平用完还给了小安。小安又送给了小乐。最后足球属于谁？"),
        ("S20", "two_hop", "书桌旁，小文把钢笔借给了小武。小南在窗边擦桌子。下课后，小武把钢笔还给了"),
    ]
    return [{"id": i, "cat": c, "prefix": p} for i, c, p in items]


def format_chat(tok, user_msg: str) -> str:
    messages = [{"role": "user", "content": user_msg}]
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def cond_sum_logp(model, tok, prefix: str, cand: str, device, add_bos: bool = False) -> float:
    bos = [tok.bos_token_id] if (add_bos and tok.bos_token_id is not None) else []
    p_ids = bos + tok.encode(prefix, add_special_tokens=False)
    full_ids = bos + tok.encode(prefix + cand, add_special_tokens=False)
    if len(full_ids) <= len(p_ids):
        c_ids = tok.encode(cand, add_special_tokens=False)
        full_ids = p_ids + c_ids
    inp = torch.tensor([full_ids[:-1]], dtype=torch.long, device=device)
    tgt = torch.tensor([full_ids[1:]], dtype=torch.long, device=device)
    logits = model(inp).logits.float()
    lp = F.log_softmax(logits, dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)[0]
    start = max(0, len(p_ids) - 1)
    return float(lp[start:].sum().item())


@torch.no_grad()
def eval_cf_mode(model, tok, cf_pairs: list[dict], device, mode: str) -> dict:
    both_ok = 0
    unb_ok = 0
    msums, mmins = [], []
    by_cat = defaultdict(lambda: [0, 0])
    by_sub = defaultdict(lambda: [0, 0])
    add_bos = (mode == "raw_bos")
    for p in cf_pairs:
        if mode == "chat_prefix":
            pa = format_chat(tok, "请紧接着续写下面的中文句子。") + p["prefix_a"]
            pb = format_chat(tok, "请紧接着续写下面的中文句子。") + p["prefix_b"]
        else:
            pa, pb = p["prefix_a"], p["prefix_b"]
        l_ga = cond_sum_logp(model, tok, pa, p["good_a"], device, add_bos=add_bos)
        l_ba = cond_sum_logp(model, tok, pa, p["bad_a"], device, add_bos=add_bos)
        l_gb = cond_sum_logp(model, tok, pb, p["good_b"], device, add_bos=add_bos)
        l_bb = cond_sum_logp(model, tok, pb, p["bad_b"], device, add_bos=add_bos)
        ma, mb = l_ga - l_ba, l_gb - l_bb
        ok = (ma > 0) and (mb > 0)
        both_ok += int(ok)
        unb_ok += int(ma + mb > 0)
        msums.append(ma + mb)
        mmins.append(min(ma, mb))
        by_cat[p["category"]][0] += int(ok)
        by_cat[p["category"]][1] += 1
        by_sub[p["subtype"]][0] += int(ok)
        by_sub[p["subtype"]][1] += 1
    return {
        "mode": mode,
        "pair_acc": both_ok,
        "unb_acc": unb_ok,
        "mean_sum": round(statistics.mean(msums), 3),
        "median_mmin": round(statistics.median(mmins), 3),
        "mean_mmin": round(statistics.mean(mmins), 3),
        "by_cat": {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_cat.items())},
        "by_sub": {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_sub.items())},
    }


@torch.no_grad()
def greedy_gen(model, tok, prompt: str, device, max_new: int = 80, add_bos: bool = False) -> str:
    bos = [tok.bos_token_id] if (add_bos and tok.bos_token_id is not None) else []
    ids = bos + tok.encode(prompt, add_special_tokens=False)
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    attn = torch.ones_like(inp)
    out = model.generate(
        inp,
        attention_mask=attn,
        max_new_tokens=max_new,
        do_sample=False,
        pad_token_id=tok.eos_token_id,
        eos_token_id=tok.eos_token_id,
    )
    new_ids = out[0, len(ids):].tolist()
    txt = tok.decode(new_ids, skip_special_tokens=True).replace("\n", " ").strip()
    return txt


def main():
    t0 = time.time()
    mdir = Path.home() / "minimind_bench/MiniMind2"
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[MiniMind2 PK fp32] loading {mdir} on {device}...")
    tok = AutoTokenizer.from_pretrained(str(mdir))
    model = AutoModelForCausalLM.from_pretrained(str(mdir), dtype=torch.float32).to(device)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())

    # Sanity check: verify fluent Chinese in native chat mode
    sanity_p = format_chat(tok, "请用一句话解释什么是光合作用。")
    sanity_a = greedy_gen(model, tok, sanity_p, device, max_new=60)
    print(f"[SANITY CHAT] {sanity_a}")

    cf_pairs = json.loads((Path.home() / "minimind_bench/eval_0040_cf.json").read_text(encoding="utf-8"))
    cf_results = {}
    for mode in ("raw_no_bos", "raw_bos", "chat_prefix"):
        res = eval_cf_mode(model, tok, cf_pairs, device, mode)
        cf_results[mode] = res
        print(f"[MiniMind2 104M 0040-CF {mode}] {res}")

    # 0043-Story in native chat mode
    story = []
    for st in build_0043_story_20():
        if st["cat"] == "two_hop" and st["prefix"].endswith("？"):
            user_msg = f"请根据下面的短文直接回答问题（一句话即可）：\n{st['prefix']}"
        else:
            user_msg = f"请紧接着下面的故事开头自然续写一两句话（不要重复开头）：\n{st['prefix']}"
        cp = format_chat(tok, user_msg)
        g_chat = greedy_gen(model, tok, cp, device, max_new=80)
        story.append({**st, "chat_greedy": g_chat})
        print(f"  [{st['id']}·{st['cat']}] {g_chat}")

    out = {
        "model": "gongjy/MiniMind2",
        "params": n_params,
        "dtype": "float32",
        "device": str(device),
        "sanity_chat": sanity_a,
        "cf_modes": cf_results,
        "story20": story,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path = Path.home() / "minimind_bench/report_minimind2_pk.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] MiniMind2 PK (fp32, 3 modes + chat story) in {out['elapsed_s']}s -> {out_path}")


if __name__ == "__main__":
    main()
