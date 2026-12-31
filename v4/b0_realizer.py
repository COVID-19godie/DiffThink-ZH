"""Round 0017 (B0 Prototype): Deterministic Protected-Field Surface Realizer & FactGuard.

Completely decoupled CPU module with zero ML dependencies:
- Structured atomic FactCard + FactPlan (never uses global string .replace()).
- Typed protected spans preserve exact characters (years, numbers, names, OOV rare chars).
- FactGuard validates exact preservation, zero missing/duplicate/residual placeholders,
  role ordering (subject vs object), polarity markers, and forbidden metadata headers.
"""

from dataclasses import dataclass, field
import re
from typing import Optional


@dataclass(frozen=True)
class ProtectedField:
    slot_id: str
    kind: str  # "person" | "location" | "year" | "date" | "number" | "work" | "entity"
    value: str
    role: str = "generic"  # "subject" | "object" | "time" | "place" | "work" | "generic"


@dataclass(frozen=True)
class FactCard:
    fact_id: str
    subject: str
    predicate: str
    obj: str
    obj_kind: str = "entity"
    polarity: str = "positive"  # "positive" | "negative"
    source_id: str = "manual"
    revision: int = 1


@dataclass(frozen=True)
class SkeletonSegment:
    """One segment in a structured writing skeleton: either free text or a bound slot_id."""
    text: Optional[str] = None
    slot_id: Optional[str] = None

    def __post_init__(self):
        if (self.text is None) == (self.slot_id is None):
            raise ValueError("SkeletonSegment must set exactly one of text or slot_id.")


@dataclass(frozen=True)
class FactPlan:
    plan_id: str
    fields: dict[str, ProtectedField]
    required_slots: tuple[str, ...]
    polarity: str = "positive"
    ordered_role_pairs: tuple[tuple[str, str], ...] = ()  # e.g. (("S0", "O0"),) means S0 must appear before O0
    allow_metadata_headers: bool = False


@dataclass
class RealizationResult:
    text: str
    slot_spans: list[dict] = field(default_factory=list)  # [{"slot_id", "kind", "role", "start", "end", "value"}]
    missing_slots: list[str] = field(default_factory=list)


@dataclass
class GuardReport:
    passed: bool
    errors: list[str] = field(default_factory=list)
    exact_match_count: int = 0
    total_protected_fields: int = 0
    oov_preserved: bool = True


_PLACEHOLDER_RE = re.compile(r"\[[A-Z_]+[0-9]*\]|\{[a-zA-Z_][a-zA-Z0-9_]*\}|<[A-Z_]+[0-9]*>")
_NEG_MARKERS = ("未", "没有", "并未", "并非", "不是", "不", "无", "从未")
_META_HEADER_RE = re.compile(r"(作者|来源|出处|参考文献|编辑)\s*[：:]")


class SurfaceRealizer:
    """B0 deterministic surface realizer using explicit structured segments."""

    def render(self, segments: list[SkeletonSegment], plan: FactPlan) -> RealizationResult:
        parts: list[str] = []
        spans: list[dict] = []
        missing: list[str] = []
        cursor = 0

        for seg in segments:
            if seg.text is not None:
                parts.append(seg.text)
                cursor += len(seg.text)
            else:
                sid = seg.slot_id
                assert sid is not None
                pf = plan.fields.get(sid)
                if pf is None:
                    missing.append(sid)
                    continue
                val = pf.value
                parts.append(val)
                spans.append({
                    "slot_id": sid,
                    "kind": pf.kind,
                    "role": pf.role,
                    "start": cursor,
                    "end": cursor + len(val),
                    "value": val,
                })
                cursor += len(val)

        return RealizationResult(text="".join(parts), slot_spans=spans, missing_slots=missing)


class FactGuard:
    """Deterministic post-realization validator for B0 protected fields & limited relations."""

    def validate(self, result: RealizationResult, plan: FactPlan) -> GuardReport:
        errors: list[str] = []
        text = result.text

        # 1. No missing bound slots from render
        if result.missing_slots:
            errors.append(f"missing_slot_def:{','.join(result.missing_slots)}")

        # 2. No residual template placeholders
        leftovers = _PLACEHOLDER_RE.findall(text)
        if leftovers:
            errors.append(f"residual_placeholder:{','.join(leftovers)}")

        # 3. Forbidden metadata headers unless explicitly permitted
        if not plan.allow_metadata_headers and _META_HEADER_RE.search(text):
            errors.append("forbidden_metadata_header")

        # 4. Exact span verification (char-for-char, no global string replace)
        seen_counts: dict[str, int] = {}
        span_by_slot: dict[str, list[dict]] = {}
        exact_ok = 0
        for sp in result.slot_spans:
            sid = sp["slot_id"]
            seen_counts[sid] = seen_counts.get(sid, 0) + 1
            span_by_slot.setdefault(sid, []).append(sp)
            expected = plan.fields.get(sid)
            if expected is None:
                errors.append(f"unexpected_slot:{sid}")
                continue
            actual = text[sp["start"] : sp["end"]]
            if actual != expected.value:
                errors.append(f"value_mismatch:{sid}:got={actual!r}:exp={expected.value!r}")
            else:
                exact_ok += 1

        # 5. Required slot presence & duplicate check
        for req in plan.required_slots:
            cnt = seen_counts.get(req, 0)
            if cnt == 0:
                errors.append(f"missing_required_slot:{req}")
            elif cnt > 1:
                errors.append(f"duplicate_slot:{req}:count={cnt}")

        # 6. Ordered role pairs (e.g. subject must precede object)
        for first_sid, second_sid in plan.ordered_role_pairs:
            s1 = span_by_slot.get(first_sid)
            s2 = span_by_slot.get(second_sid)
            if s1 and s2:
                if s1[0]["start"] >= s2[0]["start"]:
                    errors.append(f"role_order_violation:{first_sid}_after_{second_sid}")

        # 7. Polarity check (coarse surface marker guard for negative plans)
        if plan.polarity == "negative":
            if not any(m in text for m in _NEG_MARKERS):
                errors.append("polarity_missing_negation")

        return GuardReport(
            passed=(len(errors) == 0),
            errors=errors,
            exact_match_count=exact_ok,
            total_protected_fields=len(plan.required_slots),
            oov_preserved=(not any(e.startswith("value_mismatch:") for e in errors)),
        )


def build_segments_from_tokens(tokens: list[tuple[str, str]]) -> list[SkeletonSegment]:
    """Helper: [('text', '于'), ('slot', 'T0'), ...] -> list[SkeletonSegment]."""
    out = []
    for kind, val in tokens:
        if kind == "text":
            out.append(SkeletonSegment(text=val))
        elif kind == "slot":
            out.append(SkeletonSegment(slot_id=val))
        else:
            raise ValueError(f"Unknown token kind: {kind}")
    return out
