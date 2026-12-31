"""Round 0049: Astra-guided 3-branch controlled experiment on R11-1B (65.85M, 12k vocab).

Shared trunk (seed=4810 by default):
  - Bare R11-1B eval (modern_char_nll)
  - Mid-train: 400 steps (45% v10_narr / 35% v11_narr / 20% v11_rep), LR 5e-5 -> 1e-5
  - B1 SFT: 1,200 steps, LR 2e-5 -> 2e-6 (saved & evaluated independently!)

Forked branches from B1:
  - A (baseline) : 800 steps B2, LR 1e-5 -> 1e-6, delta=1.5, lam=0.12, 35% modern replay, original real_swap
  - B (conserve) : 400 steps B2, LR 6e-6 -> 1e-6, delta=1.5, lam=0.08, 45% modern replay, original real_swap
  - C (targeted) : 400 steps B2, LR 6e-6 -> 1e-6, delta=1.5, lam=0.08, 45% modern replay,
                   balanced real_swap (apologize <= 25%!),
                   + 1,200 targeted minimal-contrast pairs (grat_vs_apol, self_ref_swap, attr_keep, commonsense, cf_reg_fix),
                   per-step Margin: 2 real_swap + 2 minimal_1200 + 1 two_hop anchor!
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from build_v11_1_tok_and_bin import encode_text
from eval_0042b_r01 import RE_BYLINE, char_rep3, compute_char_nll, gen_text
from train_v10_lm_24m import PureCausalLM24M
from train_v14_0038_single_event_sft import load_clean_pairs
from train_v15_0039_role_outcome_sft import load_mined_by_cat
from train_v18_0042b_r01 import eval_bin
from train_v19_0042c_r01_margin import collate_12k, eval_cf_12k, seq_lp_12k
from train_v21_0043_full import build_0043_story_20, gen_with_ig
from train_v22_0044_run import load_cf_2000, sample_modern_passage_batch


def full_eval(model, label: str, val_mod_docs, val_narr_arr, cf_eval, enc_fn, tok2id, tok12, device, base_seed: int, t0: float) -> dict:
    cf = eval_cf_12k(model, cf_eval, tok2id, device)
    mod_nll = compute_char_nll(model, val_mod_docs, enc_fn, device)["char_nll"]
    narr_ce = eval_bin(model, val_narr_arr, 256, 32, device, max_batches=30)
    seeds_p = ["周末下午，", "今天早上，", "在科学探索中，", "当一个人遇到困难时，", "小明和朋友"]
    gens, byline_hits, rep3s = [], 0, []
    for i in range(100):
        g = gen_text(model, seeds_p[i % 5], enc_fn, tok12, device, max_new=64, temperature=0.8, top_p=0.9, seed=1000 + i)
        gens.append(g)
        if RE_BYLINE.search(g):
            byline_hits += 1
        rep3s.append(char_rep3(g))
    gen100 = {"uniq": len(set(gens)), "mean_rep3_pct": round(sum(rep3s) / len(rep3s) * 100, 2), "byline_hits": byline_hits}
    story20 = []
    for i, st in enumerate(build_0043_story_20(), 1):
        r = gen_with_ig(model, st["prefix"], enc_fn, tok2id, tok12, device, max_new=48, n_cands=5, base_seed=base_seed + i * 10)
        story20.append({**st, **r})
    rep = {
        "label": label, "cf": cf, "modern_char_nll": mod_nll,
        "val_narr_ce": round(narr_ce, 4), "gen100": gen100,
        "story20": story20, "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"[EVAL {label}] pair={cf['pair_acc']}/40 unb={cf['unb_acc']}/40 sum={cf['mean_sum']:+.3f} med={cf['median_mmin']:+.3f} cat={cf['by_cat']} sub={cf['by_sub']} | mod={mod_nll:.4f} rep3={gen100['mean_rep3_pct']}% ({rep['elapsed_s']}s)", flush=True)
    return rep


def sample_real_balanced(real_by_cat: dict[str, list], k: int, rng: random.Random) -> list[dict]:
    """Caps apologize <= 25% of picks (fixes 78.6% apologize dominance!)."""
    cats = list(real_by_cat.keys())
    non_ap = [c for c in cats if c != "apologize"]
    weights = []
    for c in cats:
        if c == "apologize":
            weights.append(0.25)
        else:
            weights.append(0.75 / max(1, len(non_ap)))
    picked = []
    for c in rng.choices(cats, weights=weights, k=k):
        pool = real_by_cat[c]
        picked.append(pool[rng.randrange(len(pool))])
    return picked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-ckpt", type=Path, default=Path(r"D:\miniDiffusion-ZH\run_0048_r11_1b\ckpt_best.pt"))
    ap.add_argument("--out", type=Path, default=Path(r"D:\miniDiffusion-ZH\run_0049_1b"))
    ap.add_argument("--seed", type=int, default=4810)
    ap.add_argument("--branches", type=str, default="A,B,C")
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)
    rng_np = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)

    tok12 = json.loads(Path(r"D:\miniDiffusion-ZH\corpus_v11_1_bin\tokenizer_12k.json").read_text(encoding="utf-8"))
    tok2id = {t: i for i, t in enumerate(tok12)}
    enc_fn = lambda s: encode_text(s, tok2id)

    ck = torch.load(args.init_ckpt, map_location=device)
    cfg = ck["cfg"]
    model = PureCausalLM24M(
        vocab_size=len(tok12), d_model=cfg["d_model"], n_layers=cfg["n_layers"],
        n_heads=cfg["n_heads"], d_ff=cfg["d_ff"], max_seq_len=cfg["ctx"],
    ).to(device)
    model.load_state_dict(ck["model"])

    val_mod_docs = []
    with Path(r"D:\miniDiffusion-ZH\corpus_v11_1_modern\val.jsonl").open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= 200:
                break
            val_mod_docs.append(json.loads(line)["text"])

    bare_nll = compute_char_nll(model, val_mod_docs, enc_fn, device)["char_nll"]
    print(f"[BARE R11-1B] val_ce={ck.get('val_ce')} modern_char_nll={bare_nll:.4f} (vs 600M=2.6172, 300M=2.7258)", flush=True)

    v10_narr = np.memmap(r"D:\miniDiffusion-ZH\corpus_0043_midtrain\v10_narr.bin", dtype=np.uint16, mode="r")
    v11_narr = np.memmap(r"D:\miniDiffusion-ZH\corpus_0043_midtrain\v11_narr.bin", dtype=np.uint16, mode="r")
    v11_arr = np.memmap(r"D:\miniDiffusion-ZH\corpus_v11_1_bin\v11_train.bin", dtype=np.uint16, mode="r")
    val_narr_arr = np.memmap(r"D:\miniDiffusion-ZH\corpus_0043_midtrain\val_narr.bin", dtype=np.uint16, mode="r")

    # Shared Stage 1: Mid-train (400 steps)
    opt_m = torch.optim.AdamW(model.parameters(), lr=5e-5, betas=(0.9, 0.95), weight_decay=0.05, fused=(device.type == "cuda"))
    for step in range(1, 401):
        lr = 5e-5 * step / 30 if step <= 30 else 1e-5 + 0.5 * (5e-5 - 1e-5) * (1.0 + math.cos(math.pi * (step - 30) / 370))
        for pg in opt_m.param_groups:
            pg["lr"] = lr
        x1, y1 = sample_modern_passage_batch(v10_narr, 14, 256, rng_np)
        x2, y2 = sample_modern_passage_batch(v11_narr, 11, 256, rng_np)
        x3, y3 = sample_modern_passage_batch(v11_arr, 7, 256, rng_np)
        xm, ym = torch.cat([x1, x2, x3], 0).to(device), torch.cat([y1, y2, y3], 0).to(device)
        opt_m.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss = F.cross_entropy(model(xm).reshape(-1, len(tok12)), ym.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_m.step()

    mid_nll = compute_char_nll(model, val_mod_docs, enc_fn, device)["char_nll"]
    print(f"[AFTER MID] modern_char_nll={mid_nll:.4f} ({time.time()-t0:.1f}s)", flush=True)

    # Load all downstream pools
    tr_replay, _ = load_clean_pairs(Path(r"D:\miniDiffusion-ZH\corpus_v11_jepa_pairs\train.jsonl"))
    mined = load_mined_by_cat(Path(r"D:\miniDiffusion-ZH\corpus_v12_0039_mined\mined_0039.jsonl"))
    care_pairs = [(json.loads(l)["a"], json.loads(l)["b"]) for l in Path(r"D:\miniDiffusion-ZH\corpus_0046\daily_action_ext.jsonl").open("r", encoding="utf-8")]
    cf_tmpl = load_cf_2000(Path(r"D:\miniDiffusion-ZH\corpus_0046\cf_3000_pairs.jsonl"))
    cf_real = load_cf_2000(Path(r"D:\miniDiffusion-ZH\corpus_0047\real_swap_clean.jsonl"))
    cf_min12 = load_cf_2000(Path(r"D:\miniDiffusion-ZH\corpus_0049\minimal_1200_pairs.jsonl"))
    cf_eval = json.loads(Path(r"D:\miniDiffusion-ZH\eval_0040_cf.json").read_text(encoding="utf-8"))

    tmpl_by_cat = defaultdict(list)
    for p in cf_tmpl:
        tmpl_by_cat[p["rel"]].append(p)
    real_by_cat = defaultdict(list)
    for p in cf_real:
        real_by_cat[p["rel"]].append(p)
    min12_by_cat = defaultdict(list)
    for p in cf_min12:
        min12_by_cat[p["rel"]].append(p)

    cat_names = ["lend", "return", "apologize", "outcome_win", "outcome_lose", "give"]
    cat_probs = [0.20, 0.20, 0.20, 0.10, 0.10, 0.20]

    # Shared Stage 2: B1 SFT (1,200 steps)
    opt1 = torch.optim.AdamW(model.parameters(), lr=2e-5, betas=(0.9, 0.95), weight_decay=0.05, fused=(device.type == "cuda"))
    for step in range(1, 1201):
        lr = 2e-5 * step / 60 if step <= 60 else 2e-6 + 0.5 * (2e-5 - 2e-6) * (1.0 + math.cos(math.pi * (step - 60) / 1140))
        for pg in opt1.param_groups:
            pg["lr"] = lr
        s_batch = [care_pairs[rng.randrange(len(care_pairs))] for _ in range(14)]
        for _ in range(4):
            p = cf_tmpl[rng.randrange(len(cf_tmpl))]
            s_batch.append((p["xa"], p["ya_pos"]))
            s_batch.append((p["xb"], p["yb_pos"]))
        for _ in range(2):
            p = tmpl_by_cat["two_hop"][rng.randrange(len(tmpl_by_cat["two_hop"]))]
            s_batch.append((p["xa"], p["ya_pos"]))
            s_batch.append((p["xb"], p["yb_pos"]))
        for _ in range(2):
            p = cf_real[rng.randrange(len(cf_real))]
            s_batch.append((p["xa"], p["ya_pos"]))
            s_batch.append((p["xb"], p["yb_pos"]))
        for cn in rng.choices(cat_names, weights=cat_probs, k=4):
            pool = mined[cn]
            s_batch.append(pool[rng.randrange(len(pool))])
        for _ in range(4):
            s_batch.append(tr_replay[rng.randrange(len(tr_replay))])
        rng.shuffle(s_batch)

        xs, ys = collate_12k(s_batch, tok2id)
        xm, ym = sample_modern_passage_batch(v11_arr, 16, 256, rng_np)
        xs, ys, xm, ym = xs.to(device), ys.to(device), xm.to(device), ym.to(device)
        opt1.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss_s = F.cross_entropy(model(xs).view(-1, len(tok12)), ys.view(-1), ignore_index=-100)
            loss_m = F.cross_entropy(model(xm).reshape(-1, len(tok12)), ym.reshape(-1))
            loss = 0.65 * loss_s + 0.35 * loss_m
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt1.step()

    b1_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
    b1_rep = full_eval(model, "B1", val_mod_docs, val_narr_arr, cf_eval, enc_fn, tok2id, tok12, device, 49100, t0)
    (args.out / f"report_0049_B1_s{args.seed}.json").write_text(json.dumps(b1_rep, ensure_ascii=False, indent=2), encoding="utf-8")
    torch.save({"model": b1_state, "cfg": cfg, "cf": b1_rep["cf"], "bare_nll": bare_nll, "branch": "B1", "seed": args.seed}, args.out / "ckpt_B1.pt")

    # Fork into A, B, C
    for br in [x.strip() for x in args.branches.split(",") if x.strip()]:
        tb = time.time()
        model.load_state_dict({k: v.to(device) for k, v in b1_state.items()})
        rng_b = random.Random(args.seed + ord(br) * 31)
        rng_np_b = np.random.default_rng(args.seed + ord(br) * 31)

        if br == "A":
            steps, lr_max, lr_min, delta, lam, mod_w = 800, 1e-5, 1e-6, 1.5, 0.12, 0.35
        elif br == "B":
            steps, lr_max, lr_min, delta, lam, mod_w = 400, 6e-6, 1e-6, 1.5, 0.08, 0.45
        elif br == "C":
            steps, lr_max, lr_min, delta, lam, mod_w = 400, 6e-6, 1e-6, 1.5, 0.08, 0.45
        else:
            raise ValueError(f"Unknown branch: {br}")

        opt2 = torch.optim.AdamW(model.parameters(), lr=lr_max, betas=(0.9, 0.95), weight_decay=0.05, fused=(device.type == "cuda"))
        real_cats = list(real_by_cat.keys())
        min12_cats = list(min12_by_cat.keys())
        print(f"\n[0049-{br} s={args.seed}] steps={steps} lr={lr_max:.1e}->{lr_min:.1e} lam={lam} mod_w={mod_w}", flush=True)

        for step in range(1, steps + 1):
            if step <= 30:
                lr = lr_max * step / 30
            else:
                prog = (step - 30) / max(1, steps - 30)
                lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
            for pg in opt2.param_groups:
                pg["lr"] = lr

            if br in ("A", "B"):
                chosen_real = []
                for _ in range(3):
                    c = rng_b.choice(real_cats)
                    pool = real_by_cat[c]
                    chosen_real.append(pool[rng_b.randrange(len(pool))])
                chosen_pairs = chosen_real + [
                    tmpl_by_cat["two_hop"][rng_b.randrange(len(tmpl_by_cat["two_hop"]))],
                    tmpl_by_cat[rng_b.choice(["apologize", "outcome", "lend", "return", "give"])][rng_b.randrange(200)],
                ]
                s_batch = [care_pairs[rng_b.randrange(len(care_pairs))] for _ in range(12)]
                for p in chosen_pairs:
                    s_batch.append((p["xa"], p["ya_pos"]))
                    s_batch.append((p["xb"], p["yb_pos"]))
                for cn in rng_b.choices(cat_names, weights=cat_probs, k=6):
                    pool = mined[cn]
                    s_batch.append(pool[rng_b.randrange(len(pool))])
            else:
                # Branch C: balanced real_swap (apologize <= 25%) + 2 minimal_1200 + 1 two_hop anchor
                chosen_real = sample_real_balanced(real_by_cat, 2, rng_b)
                chosen_min = []
                for _ in range(2):
                    c = rng_b.choice(min12_cats)
                    pool = min12_by_cat[c]
                    chosen_min.append(pool[rng_b.randrange(len(pool))])
                chosen_pairs = chosen_real + chosen_min + [tmpl_by_cat["two_hop"][rng_b.randrange(len(tmpl_by_cat["two_hop"]))]]
                # CE: ~45% modern + ~35% orig supervision + ~20% new minimal-contrast positives
                s_batch = [care_pairs[rng_b.randrange(len(care_pairs))] for _ in range(8)]
                for p in chosen_pairs:
                    s_batch.append((p["xa"], p["ya_pos"]))
                    s_batch.append((p["xb"], p["yb_pos"]))
                for _ in range(3):
                    p = cf_min12[rng_b.randrange(len(cf_min12))]
                    s_batch.append((p["xa"], p["ya_pos"]))
                    s_batch.append((p["xb"], p["yb_pos"]))
                for cn in rng_b.choices(cat_names, weights=cat_probs, k=4):
                    pool = mined[cn]
                    s_batch.append(pool[rng_b.randrange(len(pool))])

            rng_b.shuffle(s_batch)
            xs, ys = collate_12k(s_batch, tok2id)
            xm, ym = sample_modern_passage_batch(v11_arr, 16, 256, rng_np_b)
            xs, ys, xm, ym = xs.to(device), ys.to(device), xm.to(device), ym.to(device)
            opt2.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss_s = F.cross_entropy(model(xs).view(-1, len(tok12)), ys.view(-1), ignore_index=-100)
                loss_m = F.cross_entropy(model(xm).reshape(-1, len(tok12)), ym.reshape(-1))
                ce_loss = (1.0 - mod_w) * loss_s + mod_w * loss_m

            losses = []
            for p in chosen_pairs:
                lps = seq_lp_12k(model, [
                    (p["xa"], p["ya_pos"]), (p["xa"], p["ya_neg"]),
                    (p["xb"], p["yb_pos"]), (p["xb"], p["yb_neg"]),
                ], tok2id, device)
                ma, mb = lps[0] - lps[1], lps[2] - lps[3]
                lv = 0.25 * 0.5 * (F.relu(delta - ma) + F.relu(delta - mb)) + 0.75 * F.relu(delta - torch.minimum(ma, mb))
                losses.append(lv)
            rr = torch.stack(losses).mean()
            (ce_loss + lam * rr).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt2.step()
            if step % 200 == 0:
                print(f"  [{br} {step:3d}/{steps}] ce={ce_loss.item():.3f} rr={rr.item():.3f} ({time.time()-tb:.1f}s)", flush=True)

        rep = full_eval(model, br, val_mod_docs, val_narr_arr, cf_eval, enc_fn, tok2id, tok12, device, 49200 + ord(br) * 300, tb)
        rep["bare_modern_char_nll"] = bare_nll
        (args.out / f"report_0049_{br}_s{args.seed}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        torch.save({"model": model.state_dict(), "cfg": cfg, "cf": rep["cf"], "bare_nll": bare_nll, "branch": br, "seed": args.seed}, args.out / f"ckpt_{br}.pt")

    print(f"[DONE 0049 ALL] total={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
