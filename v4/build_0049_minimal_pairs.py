"""Round 0049: Build 1,200 Astra-specified targeted minimal-contrast supervision pairs.

STRICT labeling: rule-based constructed minimal-contrast supervision (zero LLM synthesis,
zero rewriting of S01-S20, strictly disjoint name pool from ALL eval sets!).

Breakdown (1,200 pairs total):
  1. grat_vs_apol   (240): Gratitude vs Apology (same people & object, flip event!)
  2. self_ref_swap  (240): Agent/Patient swap + third-person distractor (anti self-ref!)
  3. attr_keep      (160): Temperature / Wet-Dry / Open-Close state consistency!
  4. commonsense    (240): Everyday object affordance & sensible next action!
  5. cf_reg_fix     (320): 160 outcome + 160 fixed_subj transfer/give/return!
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Strictly exclude ALL names from 0040-CF, 0043-Story, and 0039 showcase!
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
    "小宇", "小曼", "阿诚", "朵朵", "阿斌", "小乔", "小夏", "阿林",
]
for nm in TRAIN_NAMES:
    assert nm not in FORBIDDEN_NAMES, f"LEAK: {nm}"


def build_1200_pairs(seed: int = 4900) -> list[dict]:
    rng = random.Random(seed)
    scenes = [
        "午后教室里，", "课间休息时，", "放学路上，", "周末清晨，",
        "傍晚家里，", "操场边，", "阅览室角落，", "社区公园里，",
        "活动室里，", "厨房餐桌旁，", "玄关门口，", "走廊转角处，",
    ]
    pairs: list[dict] = []

    # 1. GRATITUDE vs APOLOGY (240 pairs) — same people & object, flip event!
    ev_items = [
        ("水壶", "把{o}递给{b}解渴。", "把{o}碰翻洒了一地。", "微笑着说：“谢谢你，太及时了！”", "低着头说：“对不起，我马上擦干净。”"),
        ("外套", "把{o}披在{b}肩上保暖。", "把{o}不小心弄脏了。", "开心地说：“谢谢你照顾我！”", "愧疚地说：“对不起，我帮你洗干净。”"),
        ("笔记", "把整洁的{o}借给{b}复习。", "把{o}的一页撕破了。", "感激地说：“谢谢你的笔记，帮大忙了！”", "抱歉地说：“对不起，我用胶带粘好。”"),
        ("面包", "把{o}分给饿了的{b}。", "把{o}撞掉在了地上。", "高兴地说：“谢谢你和我分享！”", "红着脸说：“对不起，我赔你一个新的。”"),
        ("纸巾", "拿{o}给{b}擦手。", "把{o}全洒进了水盆里。", "笑着说：“谢谢你，真细心！”", "连声说：“对不起，我太毛躁了。”"),
        ("字典", "把{o}拿到{b}桌边帮忙查字。", "把{o}忘在家里没带还。", "真诚地说：“谢谢你帮我省了时间！”", "小声说：“对不起，明天一定带来。”"),
    ]
    for i in range(240):
        a, b = rng.sample(TRAIN_NAMES, 2)
        sc = rng.choice(scenes)
        obj, act_g, act_a, res_g, res_a = rng.choice(ev_items)
        ag = act_g.format(o=obj, b=b)
        aa = act_a.format(o=obj, b=b)
        if i % 2 == 0:
            pairs.append({
                "rel": "grat_vs_apol", "subtype": "recv_reply", "pair_id": f"GA{i:04d}",
                "xa": f"{sc}{a}{ag}{b}看着{a}，", "ya_pos": res_g,
                "xb": f"{sc}{a}{aa}{a}看着{b}，", "yb_pos": res_a,
            })
        else:
            pairs.append({
                "rel": "grat_vs_apol", "subtype": "direct_tail", "pair_id": f"GA{i:04d}",
                "xa": f"{sc}{a}{ag}{b}回头对{a}", "ya_pos": f"说：“谢谢你！”",
                "xb": f"{sc}{a}{aa}{a}连忙对{b}", "yb_pos": f"说：“对不起！”",
            })

    # 2. SELF-REF / DISTRACTOR SWAP (240 pairs) — prevent "小睿分给小睿" / "小晴向小晴道歉"
    sr_items = [
        ("曲奇", "递给", "接过盒子，", "笑着向{o}道谢并尝了一块。", "递出了半盒给{o}。"),
        ("橡皮", "借给", "用完之后，", "把橡皮认真还给了{o}。", "向{o}借了新的尺子。"),
        ("图画书", "送给", "翻开书页，", "开心地对{o}说很喜欢。", "谢谢{o}的细心推荐。"),
        ("苹果", "分给", "接过果盘，", "道谢后大口咬了一口，也分给{o}半块。", "开心地点头谢过{o}。"),
    ]
    ap_sr = [
        ("不小心踩了", "的书包", "听完赔礼，", "摆摆手原谅了{o}。", "主动向{o}鞠躬道歉。"),
        ("误会了", "拿走卡片", "搞清真相后，", "大度地拍拍{o}说没事。", "红着脸向{o}赔不是。"),
    ]
    for i in range(240):
        a, b, c = rng.sample(TRAIN_NAMES, 3)
        sc = rng.choice(scenes)
        if i % 3 != 2:
            it, v, tail, act1, _ = rng.choice(sr_items)
            pairs.append({
                "rel": "self_ref_swap", "subtype": "transfer_other", "pair_id": f"SR{i:04d}",
                "xa": f"{sc}{a}把{it}{v}{b}。{c}在旁边看书。{tail}{b}", "ya_pos": act1.format(o=a),
                "xb": f"{sc}{b}把{it}{v}{a}。{c}在旁边看书。{tail}{a}", "yb_pos": act1.format(o=b),
            })
        else:
            v, obj, tail, recv_act, _ = rng.choice(ap_sr)
            pairs.append({
                "rel": "self_ref_swap", "subtype": "apol_other", "pair_id": f"SR{i:04d}",
                "xa": f"{sc}{a}{v}{b}{obj}，主动向{b}道歉。{tail}{b}", "ya_pos": recv_act.format(o=a),
                "xb": f"{sc}{b}{v}{a}{obj}，主动向{a}道歉。{tail}{a}", "yb_pos": recv_act.format(o=b),
            })

    # 3. ATTRIBUTE CONSISTENCY (160 pairs) — warm/cold, wet/dry, open/closed, broken/intact
    attr_specs = [
        ("热腾腾的姜汤", "冰凉的果汁", "喝下暖呼呼的汤汁。", "喝下一口清凉解暑。"),
        ("刚烧开的温开水", "刚从冰箱拿出的冰水", "捧着暖手的杯子慢慢喝。", "感到一阵凉爽。"),
        ("烘干的干毛巾", "刚洗完湿漉漉的毛巾", "把湿手擦得干爽。", "拧出不少水珠晾起来。"),
        ("干燥的木柴", "被雨淋湿的木柴", "很快燃起了火苗。", "潮得难以点着。"),
        ("紧闭的窗户", "大开的窗户", "挡住了外面的冷风。", "让清新的风吹进屋子。"),
        ("亮着的台灯", "关掉的台灯", "把书桌照得十分明亮。", "让房间瞬间暗了下来。"),
        ("整洁的房间", "乱糟糟的房间", "让人心情十分舒畅。", "需要立刻动手收拾整齐。"),
        ("新鲜出炉的面包", "放硬的旧面包", "散发着松软诱人的香气。", "咬起来有点费劲。"),
    ]
    for i in range(160):
        a = rng.choice(TRAIN_NAMES)
        sc = rng.choice(scenes)
        pos_s, neg_s, pos_r, neg_r = rng.choice(attr_specs)
        pairs.append({
            "rel": "attr_keep", "subtype": "state_match", "pair_id": f"AT{i:04d}",
            "xa": f"{sc}{a}面前放着{pos_s}，", "ya_pos": pos_r,
            "xb": f"{sc}{a}面前放着{neg_s}，", "yb_pos": neg_r,
        })

    # 4. OPEN COMMONSENSE ACTIONS (240 pairs) — everyday affordances & sensible next step
    cs_specs = [
        ("口渴的小猫直叫", "走开不理它", "蹲下来倒了点干净清水喂它喝。", "没有动，继续低头看手机。"),
        ("打盹的奶奶在沙发上", "怕她着凉", "轻手轻脚拿条薄毯盖在奶奶身上。", "把窗户开得更大吹冷风。"),
        ("花盆被风吹倒了", "泥土撒在地上", "连忙跑过去扶正花盆并扫净泥土。", "抬脚把花盆踢到一边去。"),
        ("桌上的牛奶洒了一片", "流到书本边", "赶紧拿干抹布把桌面擦干净。", "往桌上又倒了一杯清水。"),
        ("屋外突然下起瓢泼大雨", "忘记收阳台衣服", "立刻跑去把晒着的衣服收进屋里。", "特意把衣服挂到雨里淋着。"),
        ("玩具小车的轮子松了", "跑起来直晃荡", "找来小螺丝刀把轮子仔细拧紧。", "用力把其他轮子也掰掉了。"),
        ("天黑了家里停了电", "屋里伸手不见五指", "摸出抽屉里的手电筒打开照明。", "戴上墨镜坐在客厅里发呆。"),
        ("刚洗完手满手是水", "想去翻新画册", "先用毛巾把双手擦干再去翻书。", "甩着手直接抓起画册乱翻。"),
    ]
    for i in range(240):
        a, b = rng.sample(TRAIN_NAMES, 2)
        sc = rng.choice(scenes)
        cond_a, tail_a, good_a, bad_a = rng.choice(cs_specs)
        # Swap pair with opposite scenario for bilateral independent hinge training
        other_specs = [x for x in cs_specs if x[0] != cond_a]
        cond_b, tail_b, good_b, bad_b = rng.choice(other_specs)
        pairs.append({
            "rel": "commonsense", "subtype": "affordance", "pair_id": f"CS{i:04d}",
            "xa": f"{sc}{cond_a}，{tail_a}，{a}", "ya_pos": good_a,
            "xb": f"{sc}{cond_b}，{tail_b}，{b}", "yb_pos": good_b,
        })

    # 5. CF REGRESSION FIX (320 pairs): 160 outcome + 160 fixed_subj
    outcomes = [
        ("羽毛球赛", "顺利获胜夺冠", "遗憾落败失利", "高兴地举起奖牌和队友击掌。", "深吸口气反思失误准备加练。"),
        ("象棋赛", "击败对手赢了第一", "大意失误输了棋局", "满意地和朋友复盘获胜招法。", "安静收拾棋子记住这次教训。"),
        ("跑步决赛", "冲线夺得金牌", "落后几步未能晋级", "脸上洋溢着灿烂笑容欢呼庆祝。", "擦干汗水暗下决心继续努力。"),
        ("演讲比赛", "发挥出色拿下冠军", "紧张忘词遭到淘汰", "自豪地把获奖证书放进书包。", "低头记下评委意见打算多练习。"),
        ("数学竞赛", "考出满分赢得金奖", "粗心算错遗憾落榜", "兴奋地回家把好消息告诉父母。", "认真订正错题本里的薄弱环节。"),
        ("跳绳测验", "打破纪录取得第一", "中途绊绳惜败对手", "开心地和同桌分享进步的喜悦。", "拍拍灰尘笑着说明天接着练。"),
    ]
    tr_items = [
        ("尺子", "做完题后，", "收好自己的尺子。", "把尺子还给了"),
        ("彩笔", "画完画后，", "盖好笔帽放回自己盒里。", "把彩笔还给了"),
        ("雨伞", "雨停进门后，", "甩干伞面靠墙放好。", "把雨伞递还给了"),
        ("字典", "查完字后，", "合上书放回自己抽屉。", "把字典还给了"),
    ]
    for i in range(160):
        a = rng.choice(TRAIN_NAMES)
        sc = rng.choice(scenes)
        game, wt, lt, wb, lb = rng.choice(outcomes)
        tail = rng.choice(["赛后，", "离开场地时，", "收拾物品时，"])
        pairs.append({
            "rel": "outcome", "subtype": "fixed_subj", "pair_id": f"OCF{i:04d}",
            "xa": f"{sc}{a}在{game}中{wt}。{tail}{a}", "ya_pos": wb,
            "xb": f"{sc}{a}在{game}中{lt}。{tail}{a}", "yb_pos": lb,
        })
    for i in range(160):
        a, b = rng.sample(TRAIN_NAMES, 2)
        sc = rng.choice(scenes)
        it, tail, own_act, ret_pre = rng.choice(tr_items)
        if i % 2 == 0:
            pairs.append({
                "rel": "lend_fix", "subtype": "fixed_subj", "pair_id": f"FX{i:04d}",
                "xa": f"{sc}{a}把{it}借给了{b}。{tail}{a}", "ya_pos": own_act,
                "xb": f"{sc}{b}把{it}借给了{a}。{tail}{a}", "yb_pos": f"{ret_pre}{b}。",
            })
        else:
            pairs.append({
                "rel": "return_fix", "subtype": "fixed_subj", "pair_id": f"FX{i:04d}",
                "xa": f"{sc}{a}把借来的{it}还给了{b}。{tail}{a}", "ya_pos": f"轻声对{b}说了谢谢。",
                "xb": f"{sc}{b}把借来的{it}还给了{a}。{tail}{a}", "yb_pos": f"把{it}接过来收进了书包。",
            })

    return pairs


def main():
    out = Path(r"D:\miniDiffusion-ZH\corpus_0049")
    out.mkdir(parents=True, exist_ok=True)
    pairs = build_1200_pairs()
    p_path = out / "minimal_1200_pairs.jsonl"
    with p_path.open("w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    txt = p_path.read_text(encoding="utf-8")
    for nm in FORBIDDEN_NAMES:
        assert nm not in txt, f"LEAKAGE DETECTED: {nm}"
    audit = {
        "total_pairs": len(pairs),
        "by_rel": dict(Counter(p["rel"] for p in pairs)),
        "zero_leak_pass": True,
        "note": "rule-based constructed minimal-contrast supervision; zero LLM synthesis; zero S01-S20 copying",
    }
    (out / "audit_0049.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
