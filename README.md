# DiffThink-ZH · 复现包说明（`repro_bundle_v1`）

> **作者**：张铭戈（Mingge Zhang）  
> **GitHub 仓库**：`https://github.com/COVID-19godie/ThinkDiff-ZH`（原名 `miniDiffusion-ZH`）  
> **致谢与敬意**：  
> 谨向开源项目 **`MiniMind`（`gongjy/MiniMind2`）** 致以由衷的敬意——正是它给了我们**“超小参数中文模型完全可以由独立开发者从零训练出来”**的信心。  
> 同时衷心感谢 **`OpenCSG`（`opencsg/chinese-fineweb-edu-v2`）**、**`智源研究院 BAAI`（`BAAI/CCI3-HQ`）**、**`CLUEbenchmark`（`CLUEWSC2020`）** 以及所有开源中文语料与工具链维护者！

---

## 一、复现包目录结构

```text
repro_bundle_v1/
├── README.md                  # 本说明文件（已脱敏，不含内部路径或密钥）
├── WEIGHTS_ZOO.md             # 公开权重索引与最小加载代码
├── corpora/                   # 清洗与编码后的复现语料（零外部权重、零密钥）
│   ├── corpus_v11_1_bin/      # 统一 12k 词表 tokenizer_12k.json + v11_{train,val,test}.bin (374.6M tok)
│   ├── corpus_v12_extra/      # 筛选编码后的增量语料 v12_extra.bin (624.1M tok, <UNK>=0.0834%)
│   ├── corpus_0044/           # 日常照料挖掘对 daily_care.jsonl (12k) + cf_2000_pairs.jsonl
│   ├── corpus_0046/           # 扩展生活动作对 daily_action_ext.jsonl (20k) + cf_3000_pairs.jsonl
│   ├── corpus_0047/           # 同语境真实交换对 real_swap_clean.jsonl (360 对)
│   └── corpus_0049/           # 定向最小对照监督对 minimal_1200_pairs.jsonl (1,200 对)
├── eval/                      # 评测基准（开发回归基准 + 公开基准）
│   ├── eval_0040_cf.json      # 反事实角色绑定开发回归基准 (40 对 = 80 题)
│   └── cluewsc_dev.json       # 官方公开中文共指消解基准 CLUEWSC2020_dev (304 条 / 196 对)
└── paper/                     # v5.0 双语论文 PDF + LaTeX + 矢量图 (fig0–fig4)
    ├── miniDiffusion_ZH_paper_zh.pdf
    ├── miniDiffusion_ZH_paper_en.pdf
    └── figures/
```

---

## 二、关联核心权重（托管于 Hugging Face）

- **综合推荐（`0049-C`）**：`ckpt_C.pt`（`252M`, `65.85M / 12k`, `unb=36/40, median_mmin=-2.317, lend=7/8`）
- **双向全对最高（`0049-A`）**：`ckpt_A.pt`（`252M`, `pair=17/40, cross=14/16, lend=7/8`）
- **干净 SFT 起点（`0049-B1`）**：`ckpt_B1.pt`（`287M`, `CLUEWSC=62.8%, mod_nll=2.6366`）
- **最强预训练底座（`R11-1B`）**：`ckpt_best.pt`（`252M`, `v11_val=3.4626 / ppl 31.90, bare auroc_mean=0.5289`）

---

## 三、一步复现命令

```bash
# 1. 复现 0049 三分支消融（从 R11-1B 底座起跑，单卡 8GB GPU 约 11 分钟）
python v4/train_v27_0049_1b_final.py --init-ckpt ckpt_best.pt --out run_0049_1b --seed 4810 --branches A,B,C

# 2. 复现公开基准 CLUEWSC2020_dev 零样本评测
python v4/eval_cluewsc_r11.py

# 3. 复现开放段落续写与对话 Demo
python v4/demo_0049c_gen.py

# 4. 复现外部只读参照 MiniMind2 (104M, fp32) 对比
python v4/eval_minimind2_pk.py
python v4/eval_cluewsc_mm2.py
```

---

## 四、数据来源与合规声明

- **预训练与回放语料**（`corpus_v11_1_bin`、`corpus_v12_extra`）：采用筛选后的公开简体中文语料（`chinese-fineweb-edu-v2`、`CCI3-HQ`），预训练流程未主动引入 LLM 合成文本；经去重、网页噪音剔除、标点规范化与繁体过滤后编码。
- **反事实监督对**（`cf_2000`、`cf_3000`、`minimal_1200`）：人工设计规则模板 + 隔离人名池程序化构造，不含任何外部 LLM 生成、改写或蒸馏。
- **第三方基准与参照**：`CLUEWSC2020_dev` 遵循原项目许可；`gongjy/MiniMind2` 与 `Qwythos-9B` 仅作只读外部参照，未纳入任何训练权重。
