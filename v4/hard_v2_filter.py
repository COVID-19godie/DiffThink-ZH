"""Round 0040: High-Precision Self-Reference Filter (Hard_v2).

Strict Astra 0039 review rules:
- ONLY rejects high-confidence structural self-reference contradictions where the current
  acting subject is unambiguous AND directly targets itself as the recipient/companion.
- Does NOT ban repeating a name, does NOT ban "自己", does NOT ban "羞愧/低头/高兴".
- Defaults to PASS (allow) on any ambiguous quote, clause switch, or omission.
"""

from __future__ import annotations

import re

# High-confidence self-directed patterns: verb + <target_name>
_SELF_TRANSFER_PATTERNS = [
    r"(?:把|将)[^，。；！？]{0,8}(?:递|交|送|塞|分|还|借|给)给(?:了)?{name}",
    r"(?:递|交|送|塞|分|还|借)给(?:了)?{name}",
    r"(?:把|将)[^，。；！？]{0,8}(?:塞|放|递|交)到{name}手(?:里|中)",
    r"和{name}一起",
    r"跟{name}一起",
    r"与{name}一起",
    r"(?:向|对|给){name}道(?:了)?个?歉",
    r"(?:向|对|给){name}说(?:了声)?[“\"]?对不起",
    r"向{name}问好",
    r"(?:向|对){name}说[“\"]?谢谢",
]


def extract_tail_subject(prefix: str, known_names: list[str] | None = None) -> str | None:
    """Extract unambiguous acting subject right at the end of prefix (e.g. '林林接过伞，' -> '林林')."""
    tail = prefix.strip()[-18:]
    # Strip trailing punctuation
    tail = re.sub(r"[，。；！？、,\s]+$", "", tail)
    # Pattern 1: "...，NAME" or "...。NAME"
    m = re.search(r"[，。；！？]([\u4e00-\u9fa5]{2,3})$", tail)
    if m:
        cand = m.group(1)
        if not any(bad in cand for bad in ("时候", "以后", "之后", "下来", "起来", "进去", "出来", "大家", "他们", "我们", "自己", "老师", "同学")):
            return cand
    # Pattern 2: "...，NAME接过/收好/收起/捧着/听完/停下/放下/收拾/走下/回到..."
    m2 = re.search(
        r"[，。；！？]([\u4e00-\u9fa5]{2,3})(?:接过|收好|收起|捧着|拿着|听完|听到|停下|放下|收拾|走下|回到|坐回|拆开|坐到|站起|咬了|尝了|吃了|看了)",
        tail,
    )
    if m2:
        cand = m2.group(1)
        if cand not in ("自己", "大家", "他们", "我们"):
            return cand
    if known_names:
        last_pos = -1
        best = None
        for nm in known_names:
            pos = tail.rfind(nm)
            if pos > last_pos:
                last_pos = pos
                best = nm
        if best and last_pos >= len(tail) - 8:
            return best
    return None


def check_hard_v2(prefix: str, cand: str, known_names: list[str] | None = None) -> tuple[bool, str]:
    """Return (ok, reason). ok=False ONLY for high-confidence self-reference contradiction."""
    subj = extract_tail_subject(prefix, known_names=known_names)
    if not subj:
        return True, "pass_no_subj"
    # Skip if continuation opens a dialogue quote or introduces a clear speaker switch right before
    c = cand.strip()
    if not c:
        return True, "pass_empty"
    # Split only the first clause before a subject-switching marker like '只听/却听/听到'
    if re.search(r"^(?:只听|却听|听到|看见|这时|忽然)", c):
        return True, "pass_clause_switch"
    # If another name immediately precedes the verb (e.g. '阿杰对林林说'), it's a valid switch!
    if re.search(r"^[\u4e00-\u9fa5]{2,3}(?:对|向|给|朝|和|跟|看着|拉着|拍着)", c) and not c.startswith(subj):
        return True, "pass_other_subj"
    # Exclude direct speech content inside quotes
    c_no_quote = re.sub(r"[“\"][^”\"]*[”\"]", "", c)
    for pat_tmpl in _SELF_TRANSFER_PATTERNS:
        pat = pat_tmpl.replace("{name}", re.escape(subj))
        m = re.search(pat, c_no_quote)
        if m:
            return False, f"self_ref:{subj}:{m.group(0)}"
    return True, "pass"
