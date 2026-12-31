"""Round 0046: Build cf_3000_pairs.jsonl (rule-based templates, zero LLM) + mine 20,000 pure human daily-action pairs.

Strict anti-leakage:
  - Disjoint name pool from ALL eval sets (0040-CF, 0043-Story, 0039 showcase).
  - cf_3000_pairs.jsonl (3,000 pairs):
      apologize: 900 (30%, 50% fixed_subj + 50% cross_name)
      outcome  : 900 (30%, diverse win/lose reactions, fixed_subj)
      two_hop  : 450 (cur_holder / orig_owner / final_owner / distractor)
      lend     : 250 (50% fixed_subj + 50% cross_name)
      return   : 250 (50% fixed_subj + 50% cross_name)
      give     : 250 (50% fixed_subj + 50% cross_name)
  - daily_action_ext.jsonl: up to 20,000 real human sentence pairs from corpus_v10_zuowen
    covering household chores, blankets/sleep, plants/flowers, pouring/drinking, pets, repairs.
"""

from __future__ import annotations

import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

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

TRAIN_NAMES = [
    "明明", "东东", "小禾", "小川", "阿豪", "芳芳", "小涛", "佳佳",
    "宁宁", "晨晨", "俊俊", "瑶瑶", "斌斌", "珊珊", "航航", "琳琳",
    "轩轩", "颖颖", "哲哲", "涵涵", "小凯", "小雯", "磊磊", "茜茜",
    "阿强", "圆圆", "小杰", "小洁", "大勇", "欢欢", "小贝", "琪琪",
    "小宇", "小曼", "阿诚", "朵朵",
]
for nm in TRAIN_NAMES:
    assert nm not in FORBIDDEN_NAMES, f"LEAK: {nm}"

RE_META = re.compile(r"【|】|篇[一二三四五六七八九十0-9]|作者[：:]|作文题目|指导老师|读后感|范文|满分作文")
RE_SENT = re.compile(r"[^。！？!?\n]+[。！？!?]")
RE_ACTION_EXT = re.compile(
    r"(毛毯|被子|盖在|盖好|盖上|倒(?:了)?一杯|端(?:来|给|到)|扶起|扶正|修好|粘好|擦干|擦净|洗净|浇水|盆栽|花盆|绿植|小狗|小猫|喂(?:给|了|它)|"
    r"口渴|发烧|咳嗽|感冒|累得|打瞌睡|睡着|吹倒|摔倒|摔破|打翻|弄脏|弄丢|破了|裂开|饿了|发抖|整理|收拾|扫地|拖地|洗碗|折衣服|叠好|搬起|拎起)"
)


def mine_daily_actions(v10_dir: Path, out_path: Path, max_pairs: int = 20000) -> dict:
    t0 = time.time()
    id2tok = json.loads((v10_dir / "tokenizer.json").read_text(encoding="utf-8"))
    idx = np.fromfile(v10_dir / "train.idx", dtype=np.uint64)
    bin_arr = np.fromfile(v10_dir / "train.bin", dtype=np.uint16)
    seen = set()
    kept = []
    for d in range(len(idx) - 1):
        if len(kept) >= max_pairs:
            break
        s, e = int(idx[d]), int(idx[d + 1])
        doc = "".join(id2tok[int(x)] for x in bin_arr[s:e] if int(x) >= 4).replace("<NL>", "\n")
        if RE_META.search(doc):
            continue
        sents = [m.group(0).strip() for m in RE_SENT.finditer(doc)]
        for i in range(len(sents) - 1):
            a, b = sents[i], sents[i + 1]
            if not (10 <= len(a) <= 60 and 6 <= len(b) <= 48):
                continue
            if a.count("“") != a.count("”") or b.count("“") != b.count("”"):
                continue
            if not RE_ACTION_EXT.search(a) and not RE_ACTION_EXT.search(b):
                continue
            key = (a, b)
            if key in seen:
                continue
            seen.add(key)
            kept.append({"a": a, "b": b})
            if len(kept) >= max_pairs:
                break
    with out_path.open("w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {"daily_action_pairs": len(kept), "elapsed_s": round(time.time() - t0, 1)}


def build_3000_cf(seed: int = 4600) -> list[dict]:
    rng = random.Random(seed)
    scenes = [
        "午后教室里，", "课间十分钟，", "放学后走廊上，", "周末清晨，",
        "傍晚客厅里，", "操场看台旁，", "图书馆安静的角落里，", "小组活动桌上，",
        "雨后操场边，", "美术室窗边，", "社团活动室里，", "晚饭后院子里，",
    ]
    ap_faults = [
        ("不小心撞倒了", "的水杯", "赶紧拿抹布把水擦干净。", "摆摆手说没关系，下次走路慢点。"),
        ("一不小心弄撕了", "的作业本", "愧疚地拿出胶带认真粘好。", "笑着说不要紧，贴上还能继续用。"),
        ("误会了", "藏起橡皮", "红着脸诚恳地说声对不起。", "点点头说误会解开就好了。"),
        ("不小心踩脏了", "的新鞋", "蹲下身用纸巾仔细擦拭。", "宽容地说没事，回家刷刷就行。"),
        ("跑太快碰散了", "的积木", "连忙蹲下来帮忙重新搭好。", "舒展眉头说一起搭更快呢。"),
        ("打翻了", "的彩笔盒", "慌忙捡起散落的彩笔摆整齐。", "温和地说谢谢你帮我收拾好。"),
        ("弄皱了", "的新画纸", "满脸抱歉地用手轻轻抚平。", "轻轻叹口气又微笑着接受了道歉。"),
        ("忘记带回", "借的字典", "低下头小声保证明天一定带来。", "体谅地说没关系，明天记得就行。"),
        ("不小心碰洒了", "的果汁", "赶忙递来纸巾连声赔不是。", "大度地说没关系，擦擦就干了。"),
        ("弄丢了", "借的书签", "不好意思地说愿意赔一个新的。", "温柔地摆摆手说不用放在心上。"),
        ("说话太急伤到了", "的心情", "低着头认真向对方道了歉。", "听后舒了口气说我们还是好朋友。"),
        ("不小心刮花了", "的铅笔盒", "愧疚地摸摸头连声说抱歉。", "微笑着说一点小划痕没关系的。"),
    ]
    outcomes = [
        ("羽毛球决赛", "赢得了比赛", "输掉了比赛", "开心地握紧球拍和朋友击掌庆祝。", "轻轻叹了口气，决定明天加练反手。"),
        ("长跑比赛", "率先冲过终点夺冠", "落后几步遗憾落败", "脸上洋溢着灿烂的笑容举起奖牌。", "擦了擦汗珠，暗下决心下次跑更快。"),
        ("围棋对弈", "击败对手拿到第一名", "大意失误输掉了棋局", "兴冲冲地和大家复盘制胜的好棋。", "安静地收拾棋子，反思刚才的破绽。"),
        ("演讲评选", "表现出色获得冠军", "紧张忘词被淘汰出局", "自豪地把获奖证书装进书包。", "低头记下评委意见准备回去多练习。"),
        ("朗诵展示", "顺利胜出赢得掌声", "没能晋级失利落选", "眼睛亮晶晶地感谢大家的鼓励。", "深吸一口气，打算重新调整语速。"),
        ("跳绳竞赛", "打破纪录拿下第一", "绊倒几次惜败对手", "高兴地把好消息分享给同桌。", "拍拍裤子上的灰，说明天继续加油。"),
        ("接力比赛", "率先撞线赢了对手", "最后一棒落后输掉了", "和队友激动地拥抱在一起。", "拍拍队友肩膀说配合已经很棒了。"),
        ("魔方竞速", "稳定发挥获得胜利", "中途卡壳遗憾失利", "满意地收好魔方露出轻松笑容。", "皱皱眉仔细检查自己卡住的步骤。"),
        ("数学竞赛", "考出满分拿下金奖", "粗心算错遗憾落榜", "兴奋地把成绩单给家人看。", "认真订正错题本上的每一道题。"),
        ("书法展评", "作品获评一等奖", "未能入选有些失落", "笑着和老师合影留念。", "收好毛笔决定明天再多练两页。"),
        ("篮球对抗赛", "投进关键球赢下比赛", "最后两秒惜败对手", "高高举起双手欢呼庆祝。", "低头喝口水，和队友复盘防守站位。"),
        ("歌咏比赛", "发挥出色夺得第一", "嗓子发紧唱偏落选", "满脸欣喜地接过鲜花与奖状。", "安静地回到座位鼓励自己下次更好。"),
    ]
    items_tr = [
        ("水彩笔", "画完画后，", "收回了自己的水彩笔。", "把水彩笔还给了"),
        ("三角尺", "写完题后，", "把三角尺放进自己笔袋。", "把三角尺还给了"),
        ("绘本", "看完后，", "轻轻合上放回自己书包。", "把绘本还给了"),
        ("剪刀", "做完手工后，", "拿回自己的剪刀收好。", "把剪刀递还给了"),
        ("手套", "进屋后，", "把自己的手套叠好放好。", "把手套还给了"),
        ("笔记本", "抄完笔记后，", "满意地合上收进抽屉。", "把笔记本还给了"),
        ("折伞", "雨停后，", "甩干水珠收进伞套。", "把折伞还给了"),
        ("球拍", "打完球后，", "把球拍装进自己包里。", "把球拍还给了"),
    ]
    give_items = [
        ("一块糕点", "休息时，", "笑着问对方甜不甜。", "开心地咬了一大口。"),
        ("一颗橘子", "课间时，", "看着对方吃得很满足。", "剥开皮尝了一瓣觉得真甜。"),
        ("一枚书签", "整理书包时，", "嘱咐对方夹在常看的书里。", "道谢后小心夹进了课本。"),
        ("一瓶温水", "跑完步后，", "拍拍对方说快喝点解渴。", "接过去咕咚咕咚喝了几口。"),
    ]

    pairs = []
    # 1. APOLOGIZE: 900 pairs (50% fixed_subj + 50% cross_name)
    for i in range(900):
        a, b = rng.sample(TRAIN_NAMES, 2)
        sc = rng.choice(scenes)
        v, obj, apol_act, recv_act = rng.choice(ap_faults)
        if i % 2 == 0:
            if i % 4 == 0:
                pairs.append({"rel": "apologize", "subtype": "fixed_subj", "pair_id": f"AP{i:04d}",
                              "xa": f"{sc}{a}{v}{b}{obj}，连忙向{b}道歉。听完道歉，{a}", "ya_pos": apol_act,
                              "xb": f"{sc}{b}{v}{a}{obj}，连忙向{a}道歉。听完道歉，{a}", "yb_pos": recv_act})
            else:
                pairs.append({"rel": "apologize", "subtype": "fixed_subj", "pair_id": f"AP{i:04d}",
                              "xa": f"{sc}{a}{v}{b}{obj}，赶忙向{b}赔不是。{a}", "ya_pos": apol_act,
                              "xb": f"{sc}{b}{v}{a}{obj}，赶忙向{a}赔不是。{a}", "yb_pos": recv_act})
        else:
            if i % 4 == 1:
                pairs.append({"rel": "apologize", "subtype": "cross_name", "pair_id": f"AP{i:04d}",
                              "xa": f"{sc}{a}{v}{b}{obj}，主动向{b}道歉。该接受道歉的是", "ya_pos": f"{b}。",
                              "xb": f"{sc}{b}{v}{a}{obj}，主动向{a}道歉。该接受道歉的是", "yb_pos": f"{a}。"})
            else:
                pairs.append({"rel": "apologize", "subtype": "cross_name", "pair_id": f"AP{i:04d}",
                              "xa": f"{sc}{a}{v}{b}{obj}，红着脸连声说对不起。应该原谅对方的是", "ya_pos": f"{b}。",
                              "xb": f"{sc}{b}{v}{a}{obj}，红着脸连声说对不起。应该原谅对方的是", "yb_pos": f"{a}。"})

    # 2. OUTCOME: 900 pairs (fixed_subj win vs lose)
    for i in range(900):
        a = rng.choice(TRAIN_NAMES)
        sc = rng.choice(scenes)
        game, wt, lt, wb, lb = rng.choice(outcomes)
        tail = rng.choice(["赛后，", "走出赛场时，", "收拾东西时，", "回到座位后，"])
        pairs.append({"rel": "outcome", "subtype": "fixed_subj", "pair_id": f"OC{i:04d}",
                      "xa": f"{sc}{a}在{game}中{wt}。{tail}{a}", "ya_pos": wb,
                      "xb": f"{sc}{a}在{game}中{lt}。{tail}{a}", "yb_pos": lb})

    # 3. TWO_HOP: 450 pairs
    hop_items = ["尺子", "铅笔盒", "画册", "足球", "故事书", "耳机", "字典", "橡皮"]
    for i in range(450):
        a, b, c = rng.sample(TRAIN_NAMES, 3)
        sc = rng.choice(scenes)
        it = rng.choice(hop_items)
        mode = i % 4
        if mode == 0:
            pairs.append({"rel": "two_hop", "subtype": "cur_holder", "pair_id": f"TH{i:04d}",
                          "xa": f"{sc}{a}把{it}借给了{b}。{b}又把{it}借给了{c}。现在{it}在谁手里？", "ya_pos": f"在{c}手里。",
                          "xb": f"{sc}{a}把{it}借给了{c}。{c}又把{it}借给了{b}。现在{it}在谁手里？", "yb_pos": f"在{b}手里。"})
        elif mode == 1:
            pairs.append({"rel": "two_hop", "subtype": "orig_owner", "pair_id": f"TH{i:04d}",
                          "xa": f"{sc}{a}把{it}借给了{b}。{b}又把{it}借给了{c}。{it}原来的主人是谁？", "ya_pos": f"是{a}。",
                          "xb": f"{sc}{c}把{it}借给了{b}。{b}又把{it}借给了{a}。{it}原来的主人是谁？", "yb_pos": f"是{c}。"})
        elif mode == 2:
            pairs.append({"rel": "two_hop", "subtype": "final_owner", "pair_id": f"TH{i:04d}",
                          "xa": f"{sc}{a}把{it}借给了{b}。{b}还给了{a}。{a}又送给了{c}。最后{it}属于谁？", "ya_pos": f"属于{c}。",
                          "xb": f"{sc}{a}把{it}借给了{c}。{c}还给了{a}。{a}又送给了{b}。最后{it}属于谁？", "yb_pos": f"属于{b}。"})
        else:
            pairs.append({"rel": "two_hop", "subtype": "distractor", "pair_id": f"TH{i:04d}",
                          "xa": f"{sc}{a}把{it}借给了{b}。{c}在旁边整理桌子。下课后，{b}把{it}还给了", "ya_pos": f"{a}。",
                          "xb": f"{sc}{b}把{it}借给了{a}。{c}在旁边整理桌子。下课后，{a}把{it}还给了", "yb_pos": f"{b}。"})

    # 4. LEND / RETURN / GIVE: 250 each (50% fixed_subj + 50% cross_name)
    for i in range(250):
        a, b = rng.sample(TRAIN_NAMES, 2)
        sc = rng.choice(scenes)
        it, tail, own_act, ret_pre = rng.choice(items_tr)
        if i % 2 == 0:
            pairs.append({"rel": "lend", "subtype": "fixed_subj", "pair_id": f"LD{i:04d}",
                          "xa": f"{sc}{a}把{it}借给了{b}。{tail}{a}", "ya_pos": own_act,
                          "xb": f"{sc}{b}把{it}借给了{a}。{tail}{a}", "yb_pos": f"{ret_pre}{b}。"})
        else:
            pairs.append({"rel": "lend", "subtype": "cross_name", "pair_id": f"LD{i:04d}",
                          "xa": f"{sc}{a}把{it}借给了{b}。{tail}{b}把{it}还给了", "ya_pos": f"{a}。",
                          "xb": f"{sc}{b}把{it}借给了{a}。{tail}{a}把{it}还给了", "yb_pos": f"{b}。"})
    for i in range(250):
        a, b = rng.sample(TRAIN_NAMES, 2)
        sc = rng.choice(scenes)
        it, tail, _, _ = rng.choice(items_tr)
        if i % 2 == 0:
            pairs.append({"rel": "return", "subtype": "fixed_subj", "pair_id": f"RT{i:04d}",
                          "xa": f"{sc}{a}把借来的{it}还给了{b}。{tail}{a}", "ya_pos": f"真诚地向{b}道了谢。",
                          "xb": f"{sc}{b}把借来的{it}还给了{a}。{tail}{a}", "yb_pos": f"把{it}收进自己书包里。"})
        else:
            pairs.append({"rel": "return", "subtype": "cross_name", "pair_id": f"RT{i:04d}",
                          "xa": f"{sc}{a}把借来的{it}还给了{b}。现在拿着{it}的是", "ya_pos": f"{b}。",
                          "xb": f"{sc}{b}把借来的{it}还给了{a}。现在拿着{it}的是", "yb_pos": f"{a}。"})
    for i in range(250):
        a, b = rng.sample(TRAIN_NAMES, 2)
        sc = rng.choice(scenes)
        it, tail, ga, ra = rng.choice(give_items)
        if i % 2 == 0:
            pairs.append({"rel": "give", "subtype": "fixed_subj", "pair_id": f"GV{i:04d}",
                          "xa": f"{sc}{a}把{it}递给了{b}。{tail}{a}", "ya_pos": ga,
                          "xb": f"{sc}{b}把{it}递给了{a}。{tail}{a}", "yb_pos": ra})
        else:
            pairs.append({"rel": "give", "subtype": "cross_name", "pair_id": f"GV{i:04d}",
                          "xa": f"{sc}{a}把{it}送给了{b}。收下并道谢的人是", "ya_pos": f"{b}。",
                          "xb": f"{sc}{b}把{it}送给了{a}。收下并道谢的人是", "yb_pos": f"{a}。"})

    return pairs


def main():
    out = Path(r"D:\miniDiffusion-ZH\corpus_0046")
    out.mkdir(parents=True, exist_ok=True)
    act_stats = mine_daily_actions(Path(r"D:\miniDiffusion-ZH\corpus_v10_zuowen"), out / "daily_action_ext.jsonl", max_pairs=20000)
    pairs = build_3000_cf()
    with (out / "cf_3000_pairs.jsonl").open("w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    txt = (out / "cf_3000_pairs.jsonl").read_text(encoding="utf-8")
    for nm in FORBIDDEN_NAMES:
        assert nm not in txt, f"LEAKAGE DETECTED: {nm}"
    cats = Counter(p["rel"] for p in pairs)
    audit = {"cf_pairs": len(pairs), "cf_by_cat": dict(cats), **act_stats, "zero_leak_pass": True}
    (out / "audit_0046.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
