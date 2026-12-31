"""Round 0042B: Build unified 12,000 hybrid tokenizer (equal-weight 20M chars v10 + 20M chars v11.1)
and encode corpus_v11_1_modern/{train,val,test}.bin (uint16).

Checks exact <UNK> rate on BOTH v11.1 val and v10 val (must be <= 0.10%).
"""

from __future__ import annotations

import argparse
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

SPECIAL = ["<PAD>", "<UNK>", "<BOS>", "<EOS>", "<NL>"]
PAD_ID, UNK_ID, BOS_ID, EOS_ID, NL_ID = 0, 1, 2, 3, 4


def sample_v10_chars(v10_dir: Path, target_chars: int, seed: int = 4201) -> list[str]:
    id2tok = json.loads((v10_dir / "tokenizer.json").read_text(encoding="utf-8"))
    idx = np.fromfile(v10_dir / "train.idx", dtype=np.uint64)
    bin_arr = np.fromfile(v10_dir / "train.bin", dtype=np.uint16)
    rng = random.Random(seed)
    n_docs = len(idx) - 1
    order = list(range(n_docs))
    rng.shuffle(order)
    texts = []
    got = 0
    for d in order:
        s, e = int(idx[d]), int(idx[d + 1])
        t = "".join(id2tok[int(x)] for x in bin_arr[s:e] if int(x) >= 4).replace("<NL>", "\n")
        texts.append(t)
        got += len(t)
        if got >= target_chars:
            break
    return texts


def sample_v11_chars(v11_jsonl: Path, target_chars: int, seed: int = 4202) -> list[str]:
    rng = random.Random(seed)
    texts = []
    got = 0
    with v11_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if rng.random() > 0.12:
                continue
            r = json.loads(line)
            t = r["text"]
            texts.append(t)
            got += len(t)
            if got >= target_chars:
                break
    return texts


def build_hybrid_vocab(texts: list[str], vocab_size: int = 12000) -> list[str]:
    char_cnt = Counter()
    word_cnt = Counter()
    re_cjk_seq = re.compile(r"[\u4e00-\u9fff]{2,}")
    for t in texts:
        t2 = t.replace("\n", "")
        char_cnt.update(t2)
        for seg in re_cjk_seq.findall(t2):
            n = len(seg)
            for i in range(n - 1):
                word_cnt[seg[i : i + 2]] += 1
            for i in range(n - 2):
                word_cnt[seg[i : i + 3]] += 1

    # Single-char priority: cover all chars appearing >= 3 times (up to 7,500 chars)
    single_cap = min(7500, vocab_size - len(SPECIAL) - 2000)
    chars = [c for c, cnt in char_cnt.most_common(single_cap) if cnt >= 3 and c not in SPECIAL]
    used = set(SPECIAL) | set(chars)
    remain = vocab_size - len(used)
    words = [w for w, _ in word_cnt.most_common(remain * 2) if w not in used][:remain]
    vocab = SPECIAL + chars + words
    assert len(vocab) <= vocab_size
    return vocab


def encode_text(text: str, tok2id: dict[str, int]) -> list[int]:
    ids = [BOS_ID]
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch == "\n":
            ids.append(NL_ID)
            i += 1
            continue
        matched = None
        if i + 3 <= n and text[i : i + 3] in tok2id:
            matched = tok2id[text[i : i + 3]]
            i += 3
        elif i + 2 <= n and text[i : i + 2] in tok2id:
            matched = tok2id[text[i : i + 2]]
            i += 2
        else:
            matched = tok2id.get(ch, UNK_ID)
            i += 1
        ids.append(matched)
    ids.append(EOS_ID)
    return ids


def encode_split(jsonl_path: Path, out_bin: Path, tok2id: dict[str, int]) -> dict:
    tot_tok = 0
    unk_tok = 0
    docs = 0
    chars = 0
    with jsonl_path.open("r", encoding="utf-8") as fin, out_bin.open("wb") as fout:
        buf = []
        for line in fin:
            r = json.loads(line)
            t = r["text"]
            chars += len(t)
            ids = encode_text(t, tok2id)
            tot_tok += len(ids)
            unk_tok += sum(1 for x in ids if x == UNK_ID)
            buf.extend(ids)
            docs += 1
            if len(buf) >= 1_000_000:
                np.asarray(buf, dtype=np.uint16).tofile(fout)
                buf.clear()
        if buf:
            np.asarray(buf, dtype=np.uint16).tofile(fout)
    return {
        "docs": docs,
        "chars": chars,
        "tokens": tot_tok,
        "unk_tokens": unk_tok,
        "unk_rate": round(unk_tok / max(1, tot_tok), 6),
        "chars_per_tok": round(chars / max(1, tot_tok), 3),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v10", type=Path, required=True)
    parser.add_argument("--v11", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, default=12000)
    args = parser.parse_args()

    t0 = time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    print("[1/4] Sampling 20M chars each from v10 and v11.1...")
    t_v10 = sample_v10_chars(args.v10, 20_000_000)
    t_v11 = sample_v11_chars(args.v11 / "train.jsonl", 20_000_000)
    print(f"  v10 docs={len(t_v10)}, v11 docs={len(t_v11)}")

    print(f"[2/4] Building unified {args.vocab_size} hybrid vocab...")
    vocab = build_hybrid_vocab(t_v10 + t_v11, vocab_size=args.vocab_size)
    tok2id = {t: i for i, t in enumerate(vocab)}
    (args.out / "tokenizer_12k.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    n_single = sum(1 for t in vocab if len(t) == 1)
    n_multi = sum(1 for t in vocab if len(t) > 1 and t not in SPECIAL)
    print(f"  vocab_len={len(vocab)} (single_chars={n_single}, multi_words={n_multi})")

    print("[3/4] Encoding v11.1 train/val/test to uint16 bins...")
    v11_stats = {}
    for sp in ("train", "val", "test"):
        v11_stats[sp] = encode_split(args.v11 / f"{sp}.jsonl", args.out / f"v11_{sp}.bin", tok2id)
        print(f"  v11_{sp}: {v11_stats[sp]}")

    print("[4/4] Checking <UNK> on v10 val split...")
    id2_old = json.loads((args.v10 / "tokenizer.json").read_text(encoding="utf-8"))
    idx_old = np.fromfile(args.v10 / "val.idx", dtype=np.uint64)
    bin_old = np.fromfile(args.v10 / "val.bin", dtype=np.uint16)
    tot_v10, unk_v10 = 0, 0
    for d in range(len(idx_old) - 1):
        s, e = int(idx_old[d]), int(idx_old[d + 1])
        txt = "".join(id2_old[int(x)] for x in bin_old[s:e] if int(x) >= 4).replace("<NL>", "\n")
        ids = encode_text(txt, tok2id)
        tot_v10 += len(ids)
        unk_v10 += sum(1 for x in ids if x == UNK_ID)
    v10_val_unk = round(unk_v10 / max(1, tot_v10), 6)
    print(f"  v10_val_unk_rate={v10_val_unk} ({v10_val_unk*100:.4f}%)")

    audit = {
        "vocab_size": len(vocab),
        "single_chars": n_single,
        "multi_words": n_multi,
        "v11_splits": v11_stats,
        "v10_val_unk_rate": v10_val_unk,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (args.out / "tok_12k_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] 12k tokenizer & bins built in {audit['elapsed_sec']}s")


if __name__ == "__main__":
    main()
