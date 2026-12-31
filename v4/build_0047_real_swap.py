"""Round 0047: Mine REAL natural multi-entity / polarity-flip CF pairs from pure human corpus_v11_1_modern.

Zero LLM synthesis. Zero rigid templates.
Produces hard, non-saturating counterfactual pairs directly from natural human Chinese sentences:
  1. real_outcome_flip: real sentence containing a win/lose cue + real human reaction next sentence.
     Flips ONLY the outcome cue (e.g. 赢得<->输掉, 夺冠<->落败, 赢了<->输了, 获胜<->失利, 成功<->失败, 第一名<->淘汰)
     so prefix x_a / x_b share the exact natural human context!
  2. real_role_swap: real sentence containing TWO distinct Chinese entity mentions (e.g. 小明/小红 or named pronouns 他/她 or 2-3 char names from safe real pairs)
     with transfer / apologize verbs (借给, 还给, 送给, 递给, 道歉, 赔不是), swapping E1 <-> E2 in x_b while flipping E1 <-> E2 in y_b_pos!
  3. mined_0039_hard: pairs from mined_0039.jsonl (apologize/outcome_win/outcome_lose/lend/return/give) paired as hard cross-polarity Margin pairs.

Strict anti-leakage against FORBIDDEN_NAMES (0040-CF, 0043-Story, 0039 showcase).
"""

from __future__ import annotations

import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

FORBIDDEN_NAMES = {
    "浩然", "雅婷", "嘉诚", "欣怡", "子轩", "语桐", "宇航", "婉莹",
    "俊熙", "诗涵", "泽宇", "可欣", "瑞霖", "梓晴", "皓轩", "若曦",
    "嘉雯", "阿哲", "佩佩", "小森", "小桐", "小睿", "小朗", "小菲",
    "小诺", "小可", "小程", "小晴", "小航", "小欣", "小涵", "小泽",
    "小雅", "小铭", "小枫", "小竹", "小羽", "小安", "小平", "小乐",
    "小文", "小武", "小南", "小明", "小红", "小军", "小华", "小丽",
    "阿杰", "小雪", "小刚", "小美",
}

RE_SENT = re.compile(r"[^。！？!?\n]+[。！？!?]")
RE_META = re.compile(r"【|】|作者[：:]|来源[：:]|点击|转发|公众号|版权|转载|第[0-9一二三四五六七八九十]+章")

OUTCOME_FLIPS = [
    ("赢得了", "输掉了"),
    ("赢了", "输了"),
    ("获胜", "失利"),
    ("夺得了冠军", "遗憾落败"),
    ("获得冠军", "惨遭淘汰"),
    ("赢得了冠军", "输掉了比赛"),
    ("拿了第一", "排在最后"),
    ("取得了胜利", "遭遇了失败"),
    ("成功了", "失败了"),
    ("考得很好", "考砸了"),
    ("晋级了", "被淘汰了"),
]

# Transfer/apology with two distinct real entities (he/she, common pairs, or 爸爸/妈妈/哥哥/弟弟/姐姐/妹妹/老师/同学/朋友)
ENTITY_PAIRS = [
    ("他", "她"),
    ("哥哥", "弟弟"),
    ("姐姐", "妹妹"),
    ("哥哥", "妹妹"),
    ("爸爸", "妈妈"),
    ("妈妈", "女儿"),
    ("爸爸", "儿子"),
    ("老师", "学生"),
    ("老师", "同学"),
    ("班长", "同学"),
    ("甲", "乙"),
    ("小王", "小李"),
    ("小张", "小刘"),
    ("小陈", "小杨"),
    ("小赵", "小黄"),
    ("小周", "小吴"),
]

REL_VERBS = {
    "lend": re.compile(r"借给"),
    "return": re.compile(r"还给"),
    "give": re.compile(r"送给|递给|交给"),
    "apologize": re.compile(r"向.{1,3}(?:道歉|赔不是|说对不起|赔礼)|对.{1,3}(?:说对不起|道歉)"),
}


def has_forbidden(s: str) -> bool:
    for nm in FORBIDDEN_NAMES:
        if nm in s:
            return True
    return False


def swap_pair_in_text(s: str, a: str, b: str) -> str:
    tmp = "\x00SWP\x00"
    return s.replace(a, tmp).replace(b, a).replace(tmp, b)


def mine_from_v11(v11_train: Path, max_per_cat: int = 800) -> list[dict]:
    t0 = time.time()
    out: list[dict] = []
    counts = Counter()
    seen = set()

    with v11_train.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            if all(counts[k] >= max_per_cat for k in ("outcome", "apologize", "lend", "return", "give")):
                break
            try:
                doc = json.loads(line)["text"]
            except Exception:
                continue
            if len(doc) < 40 or RE_META.search(doc):
                continue
            sents = [m.group(0).strip() for m in RE_SENT.finditer(doc)]
            for i in range(len(sents) - 1):
                a, b = sents[i], sents[i + 1]
                if not (12 <= len(a) <= 72 and 8 <= len(b) <= 56):
                    continue
                if a.count("“") != a.count("”") or b.count("“") != b.count("”"):
                    continue
                if has_forbidden(a) or has_forbidden(b):
                    continue

                # 1. Real outcome flip (exact natural human sentence, flipped cue!)
                if counts["outcome"] < max_per_cat:
                    matched_flip = None
                    for pos_w, neg_w in OUTCOME_FLIPS:
                        if pos_w in a and neg_w not in a:
                            matched_flip = (pos_w, neg_w)
                            break
                        if neg_w in a and pos_w not in a:
                            matched_flip = (neg_w, pos_w)
                            break
                    if matched_flip is not None:
                        w1, w2 = matched_flip
                        key = ("oc", a[:24], b[:24])
                        if key not in seen:
                            seen.add(key)
                            xa = a
                            xb = a.replace(w1, w2, 1)
                            # Keep pair only if continuation b is non-trivial & no exact repeat
                            if xa != xb and b not in a:
                                out.append({
                                    "rel": "outcome", "subtype": "real_flip",
                                    "pair_id": f"ROC{counts['outcome']:04d}",
                                    "xa": xa, "ya_pos": b,
                                    "xb": xb, "yb_pos": b,  # placeholder replaced below with opposite-polarity real reaction
                                    "orig_pol": "win" if w1 in dict(OUTCOME_FLIPS) else "lose",
                                })
                                counts["outcome"] += 1
                                continue

                # 2. Real two-entity role swap
                for e1, e2 in ENTITY_PAIRS:
                    if e1 in a and e2 in a and (e1 in b or e2 in b):
                        for rel, pat in REL_VERBS.items():
                            if counts[rel] >= max_per_cat:
                                continue
                            if not pat.search(a):
                                continue
                            key = (rel, a[:24], b[:24])
                            if key in seen:
                                continue
                            seen.add(key)
                            xa, ya = a, b
                            xb, yb = swap_pair_in_text(a, e1, e2), swap_pair_in_text(b, e1, e2)
                            if xa != xb and ya != yb:
                                out.append({
                                    "rel": rel, "subtype": "real_swap",
                                    "pair_id": f"RSW_{rel}_{counts[rel]:04d}",
                                    "xa": xa, "ya_pos": ya,
                                    "xb": xb, "yb_pos": yb,
                                })
                                counts[rel] += 1
                                break
                        break
            if (line_idx + 1) % 50000 == 0:
                print(f"[SCAN {line_idx+1}] counts={dict(counts)} ({time.time()-t0:.1f}s)", flush=True)

    # Post-pair outcome reactions with opposite-polarity REAL human reactions!
    oc_wins = [p for p in out if p["rel"] == "outcome" and p["orig_pol"] == "win"]
    oc_loses = [p for p in out if p["rel"] == "outcome" and p["orig_pol"] == "lose"]
    non_oc = [p for p in out if p["rel"] != "outcome"]
    rng = random.Random(4700)
    rng.shuffle(oc_wins)
    rng.shuffle(oc_loses)
    paired_oc = []
    n_oc = min(len(oc_wins), len(oc_loses))
    for i in range(n_oc):
        pw, pl = oc_wins[i], oc_loses[i]
        paired_oc.append({
            "rel": "outcome", "subtype": "real_outcome_pair",
            "pair_id": f"ROC{i:04d}",
            "xa": pw["xa"], "ya_pos": pw["ya_pos"],
            "xb": pw["xb"], "yb_pos": pl["ya_pos"],
        })
    # Also add pure cross-doc win vs lose reaction swap using the lose items
    final = non_oc + paired_oc
    return final


def supplement_from_mined0039(mined_path: Path, existing: list[dict], target_ap: int = 800, target_oc: int = 800) -> list[dict]:
    by_cat = defaultdict(list)
    with mined_path.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if has_forbidden(r["a"]) or has_forbidden(r["b"]):
                continue
            sr = str(r.get("sub_rel") or "")
            rl = str(r.get("rel") or "")
            if rl == "outcome":
                cat_key = "outcome_lose" if "lose" in sr else "outcome_win"
            else:
                cat_key = rl
            by_cat[cat_key].append((r["a"], r["b"]))

    rng = random.Random(4701)
    # Real outcome hard cross-polarity pairs from mined_0039
    oc_cur = sum(1 for p in existing if p["rel"] == "outcome")
    need_oc = max(0, target_oc - oc_cur)
    wins = list(by_cat["outcome_win"])
    loses = list(by_cat["outcome_lose"])
    rng.shuffle(wins)
    rng.shuffle(loses)
    for i in range(min(need_oc, len(wins), len(loses))):
        wa, wb = wins[i]
        la, lb = loses[i]
        existing.append({
            "rel": "outcome", "subtype": "mined_0039_hard",
            "pair_id": f"MOC{i:04d}",
            "xa": wa, "ya_pos": wb,
            "xb": la, "yb_pos": lb,
        })

    # Real apologize role swap where possible, else natural apologize reaction contrast with two real contexts
    ap_cur = sum(1 for p in existing if p["rel"] == "apologize")
    need_ap = max(0, target_ap - ap_cur)
    aps = list(by_cat["apologize"])
    rng.shuffle(aps)
    added_ap = 0
    for i in range(len(aps)):
        if added_ap >= need_ap:
            break
        a, b = aps[i]
        swapped = False
        for e1, e2 in ENTITY_PAIRS:
            if e1 in a and e2 in a and (e1 in b or e2 in b):
                xb, yb = swap_pair_in_text(a, e1, e2), swap_pair_in_text(b, e1, e2)
                if xb != a and yb != b:
                    existing.append({
                        "rel": "apologize", "subtype": "mined_0039_swap",
                        "pair_id": f"MAP{added_ap:04d}",
                        "xa": a, "ya_pos": b,
                        "xb": xb, "yb_pos": yb,
                    })
                    added_ap += 1
                    swapped = True
                    break
        if not swapped and "我" in a and "他" in a and ("我" in b or "他" in b):
            xb, yb = swap_pair_in_text(a, "我", "他"), swap_pair_in_text(b, "我", "他")
            if xb != a and yb != b:
                existing.append({
                    "rel": "apologize", "subtype": "mined_0039_swap_it",
                    "pair_id": f"MAP{added_ap:04d}",
                    "xa": a, "ya_pos": b,
                    "xb": xb, "yb_pos": yb,
                })
                added_ap += 1
    return existing


def main():
    t0 = time.time()
    out = Path(r"D:\miniDiffusion-ZH\corpus_0047")
    out.mkdir(parents=True, exist_ok=True)
    pairs = mine_from_v11(Path(r"D:\miniDiffusion-ZH\corpus_v11_1_modern\train.jsonl"), max_per_cat=800)
    pairs = supplement_from_mined0039(Path(r"D:\miniDiffusion-ZH\corpus_v12_0039_mined\mined_0039.jsonl"), pairs, target_ap=800, target_oc=800)

    out_path = out / "real_swap_pairs.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    txt = out_path.read_text(encoding="utf-8")
    for nm in FORBIDDEN_NAMES:
        assert nm not in txt, f"LEAKAGE: {nm}"

    by_rel = Counter(p["rel"] for p in pairs)
    by_sub = Counter(p["subtype"] for p in pairs)
    rng = random.Random(47)
    samples = rng.sample(pairs, min(12, len(pairs)))
    audit = {
        "total_pairs": len(pairs),
        "by_rel": dict(by_rel),
        "by_subtype": dict(by_sub),
        "zero_leak_pass": True,
        "elapsed_s": round(time.time() - t0, 1),
        "samples": samples,
    }
    (out / "audit_0047.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in audit.items() if k != "samples"}, ensure_ascii=False, indent=2))
    print("--- SAMPLES ---")
    for s in samples[:6]:
        print(f"[{s['rel']}·{s['subtype']}] A: {s['xa'][:45]} -> {s['ya_pos'][:35]} | B: {s['xb'][:45]} -> {s['yb_pos'][:35]}")


if __name__ == "__main__":
    main()
