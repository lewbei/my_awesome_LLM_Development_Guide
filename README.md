# How Large Language Models Are Actually Built: The Complete Ecosystem

> From 7M parameters to 2T MoE -- every stage, every tool, every number.
> Updated through February 2026: includes DeepSeek-V3.2, LLaMA 4, Qwen3, GPT-5,
> Claude Opus 4.6, Kimi K2.5, Grok 4, Gemini 3, and gpt-oss.

This document covers the **entire LLM ecosystem**: training pipeline, data
engineering, infrastructure, evaluation, quantization, serving, distillation,
safety, failure modes, and more. Real numbers from published technical reports.

---

## Table of Contents

1. [The Big Picture: LLM Training Pipeline](#1-the-big-picture-llm-training-pipeline)
2. [Scaling Laws: How Much Data Per Model Size?](#2-scaling-laws-how-much-data-per-model-size)
3. [Stage 0: Tokenizer Training (Deep Dive)](#3-stage-0-tokenizer-training-deep-dive)
4. [Stage 1: Data Pipeline (Deep Dive)](#4-stage-1-data-pipeline-deep-dive)
5. [Stage 2: Pre-Training (The Foundation)](#5-stage-2-pre-training-the-foundation)
6. [Stage 3: Mid-Training / Continued Pre-Training](#6-stage-3-mid-training--continued-pre-training)
7. [Stage 4: Supervised Fine-Tuning (SFT)](#7-stage-4-supervised-fine-tuning-sft)
8. [Stage 5: Preference Alignment (RLHF / DPO) -- Deep Dive](#8-stage-5-preference-alignment-rlhf--dpo----deep-dive)
9. [Stage 6: Reasoning Training (RLVR / GRPO)](#9-stage-6-reasoning-training-rlvr--grpo)
10. [Mixture of Experts (MoE) Architecture](#10-mixture-of-experts-moe-architecture)
11. [Training Infrastructure & Parallelism](#11-training-infrastructure--parallelism)
12. [Training Failure Modes & Diagnostics](#12-training-failure-modes--diagnostics)
13. [Evaluation Pipelines (Base, SFT, RL)](#13-evaluation-pipelines-base-sft-rl)
14. [Knowledge Distillation & Synthetic Data](#14-knowledge-distillation--synthetic-data)
15. [Quantization & Compression](#15-quantization--compression)
16. [Inference Serving & Deployment](#16-inference-serving--deployment)
17. [Context Length Extension](#17-context-length-extension)
18. [Safety, Red-Teaming & Guardrails](#18-safety-red-teaming--guardrails)
19. [Model Size Progression: Who Trained What](#19-model-size-progression-who-trained-what)
20. [Common Pretraining Datasets](#20-common-pretraining-datasets)
21. [Common SFT & Preference Datasets](#21-common-sft--preference-datasets)
22. [Compute & Cost Estimates by Scale](#22-compute--cost-estimates-by-scale)
23. [Architecture Decisions at Each Scale](#23-architecture-decisions-at-each-scale)
24. [The Typical Development Lifecycle](#24-the-typical-development-lifecycle)
25. [Evolution of Transformer Components (2017-2026)](#25-evolution-of-transformer-components-2017-2026)
26. [Key References & Papers](#26-key-references--papers)

---

## 1. The Big Picture: LLM Training Pipeline

Every modern LLM goes through these stages (not all are always used):

```
Tokenizer Training
       |
       v
  Data Collection --> Filtering --> Dedup --> Quality Scoring --> Mixing
       |
       v
  PRE-TRAINING  (unsupervised, next-token prediction)
  [The most expensive stage -- consumes 99%+ of total compute]
       |
       v
  MID-TRAINING  (domain-specific continued pre-training, long-context)
       |
       v
  SUPERVISED FINE-TUNING (SFT)  (instruction following)
       |
       v
  PREFERENCE ALIGNMENT  (RLHF, DPO, KTO, SimPO)
       |
       v
  REASONING TRAINING  (RLVR, GRPO, DAPO -- 2025 focus)
       |
       v
  EVALUATION  (benchmarks, human eval, safety checks)
       |
       v
  QUANTIZATION  (GPTQ, AWQ, GGUF -- compress for deployment)
       |
       v
  SERVING  (vLLM, SGLang, TGI -- production inference)
```

**Key insight**: Pre-training creates the "brain" (world knowledge, language
understanding, reasoning capacity). Everything after pre-training is about
steering that brain to be helpful, safe, and aligned with human preferences.
Post-training (SFT + alignment) typically uses <1% of the data and <1% of the
compute compared to pre-training.

---

## 2. Scaling Laws: How Much Data Per Model Size?

### Chinchilla Scaling Law (2022, DeepMind)

The landmark "Training Compute-Optimal Large Language Models" paper by Hoffmann
et al. established that **for a fixed compute budget, model size and training
tokens should scale roughly equally**. The rule of thumb:

> **Optimal tokens ~= 20x parameters**

| Model Size | Chinchilla-Optimal Tokens | Example |
|-----------|--------------------------|---------|
| 7M | ~140M | Quick smoke tests |
| 70M | ~1.4B | Pythia-70M |
| 125M | ~2.5B | GPT-2 Small |
| 350M | ~7B | GPT-2 Medium |
| 1B | ~20B | - |
| 7B | ~140B | - |
| 13B | ~260B | - |
| 70B | ~1.4T | Chinchilla (70B/1.4T) |
| 175B | ~3.5T | - |
| 405B | ~8T | - |

### The LLaMA Approach: Over-Training

In practice, **nobody follows Chinchilla optimally anymore**. LLaMA 1 (2023)
showed that training **smaller models on more data** gives better
**inference-optimal** models. The reasoning: you pay training cost once, but
inference cost every time someone uses the model.

**Modern rule of thumb (2024-2025):**

> **Tokens = 50-200x parameters** (far beyond Chinchilla-optimal)

| Model | Params | Tokens Trained | Ratio |
|-------|--------|---------------|-------|
| GPT-2 (2019) | 1.5B | ~40B | 27x |
| LLaMA 1 (2023) | 7B | 1.0T | 143x |
| LLaMA 1 (2023) | 65B | 1.4T | 22x |
| LLaMA 2 (2023) | 7B | 2.0T | 286x |
| LLaMA 2 (2023) | 70B | 2.0T | 29x |
| TinyLlama (2024) | 1.1B | 3.0T | 2,727x |
| LLaMA 3 (2024) | 8B | 15T | 1,875x |
| LLaMA 3 (2024) | 70B | 15T | 214x |
| LLaMA 3 (2024) | 405B | 15T | 37x |
| Qwen 2.5 (2024) | 72B | 18T | 250x |
| DeepSeek-V3 (2024)| 671B (37B active) | 14.8T | 400x (active) |
| SmolLM2 (2024) | 135M | 2T | 14,815x |
| SmolLM2 (2024) | 1.7B | 11T | 6,471x |
| MiniCPM (2024) | 2.4B | 1.06T | 442x |
| Qwen3 (2025) | 235B (22B active) | 36T+ | 1,636x (active) |
| Qwen3-Max (2025) | 1T+ MoE | 36T | ~720x (active est.) |
| Kimi K2.5 (2026) | 1T (32B active) | 15T+ | 469x (active) |

**Takeaway**: Modern small models train on absurd token-to-parameter ratios.
A 1B model might see 1-3T tokens vs. Chinchilla's suggestion of 20B.

---

## 3. Stage 0: Tokenizer Training (Deep Dive)

Before any model training, you need a tokenizer -- the component that converts
text into integers the model can process.

### What a Tokenizer Does

```
Input:  "Hello, world! The cat sat on the mat."
Output: [15496, 11, 995, 0, 383, 3797, 3332, 319, 262, 2603, 13]
```

Tokenization determines:
- How many tokens a document consumes (affects training cost directly)
- How well non-English/code/math is represented
- The embedding table size (vocab_size x hidden_dim parameters)

### Tokenizer Algorithms

| Algorithm | How It Works | Used By |
|-----------|-------------|---------|
| **BPE** (Byte-Pair Encoding) | Starts from bytes/chars, iteratively merges most frequent pairs | GPT-2, GPT-4, LLaMA 3, Qwen, DeepSeek |
| **Unigram** | Starts from large vocab, prunes least useful tokens using likelihood | SentencePiece (T5, mBART) |
| **WordPiece** | Like BPE but uses likelihood-based merging | BERT, DistilBERT |
| **Byte-level BPE** | Operates on raw bytes (0-255), then merges | GPT-2 (original), most modern models |

### BPE Algorithm (Step-by-Step)

```
1. Start with base vocabulary: all 256 bytes (0x00-0xFF)
2. Tokenize corpus at byte level
3. Count all adjacent pairs: ("t","h")=54321, ("th","e")=43210, ...
4. Merge the most frequent pair into a new token: "t"+"h" -> "th" (token 256)
5. Repeat from step 3 until vocabulary reaches target size

Each merge is recorded in a "merges" file.
At inference time, replay merges in order to tokenize new text.
```

### How to Train a Tokenizer

```python
# Using HuggingFace tokenizers library
from tokenizers import Tokenizer, models, trainers, pre_tokenizers

tokenizer = Tokenizer(models.BPE())
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)

trainer = trainers.BpeTrainer(
    vocab_size=32000,           # Target vocabulary size
    min_frequency=2,            # Min occurrences to keep a merge
    special_tokens=["<s>", "</s>", "<pad>", "<unk>"]
)

# Train on a representative corpus (10-100GB of text)
tokenizer.train(files=["corpus_part1.txt", "corpus_part2.txt"], trainer=trainer)
tokenizer.save("my_tokenizer.json")
```

```python
# Using SentencePiece (used by LLaMA 1/2, Mistral)
import sentencepiece as spm

spm.SentencePieceTrainer.train(
    input="corpus.txt",
    model_prefix="my_tokenizer",
    vocab_size=32000,
    model_type="bpe",           # or "unigram"
    character_coverage=0.9995,  # For multilingual
    byte_fallback=True,         # Handle unknown chars via bytes
    split_digits=True,          # Split each digit: "123" -> "1","2","3"
    allow_whitespace_only_pieces=True,
)
```

### Implementation Libraries

| Library | Maintained By | Speed | Features | Used By |
|---------|-------------|-------|----------|---------|
| **tiktoken** | OpenAI | Extremely fast (Rust) | Encode/decode only, no training | GPT-3.5/4, LLaMA 3, Qwen |
| **SentencePiece** | Google | Fast (C++) | BPE + Unigram, training + inference | LLaMA 1/2, Mistral, T5 |
| **tokenizers** | HuggingFace | Very fast (Rust) | All algorithms, full training pipeline | Universal |

### Common Tokenizer Choices

| Model | Library | Algorithm | Vocab Size | Notes |
|-------|---------|-----------|-----------|-------|
| GPT-2 | tiktoken | BPE | 50,257 | First widely-used byte-level BPE |
| LLaMA 1/2 | SentencePiece | BPE | 32,000 | Byte fallback, digit splitting |
| LLaMA 3 | tiktoken | BPE | 128,256 | 4x larger vocab, better compression |
| Qwen 2.5 | tiktoken | BPE | 151,643 | Very large, strong multilingual |
| DeepSeek-V3 | Custom | BPE | 129,280 | Optimized for code + Chinese |
| Mistral | SentencePiece | BPE | 32,768 | Small, efficient |
| Gemma | SentencePiece | BPE | 256,000 | Massive vocab for multilingual |

### Vocabulary Size Trade-offs

| Vocab Size | Pros | Cons |
|-----------|------|------|
| **32K** | Small embedding table, less params | Poor compression for non-English, code |
| **64K** | Good middle ground | - |
| **128K** | Excellent compression, fewer tokens per document | Large embedding layer (+~100M params for d=768) |
| **256K** | Best compression, great multilingual | Embedding table dominates small models |

**2024-2025 trend**: 128K is the sweet spot. LLaMA 3 increased from 32K to
128K. This improved compression ratio by ~15%, meaning the same text takes
~15% fewer tokens = 15% faster training & inference.

**Impact on small models**: For a 125M parameter model with d=768:
- 32K vocab: embedding = 32K x 768 = 24.6M params (20% of model)
- 128K vocab: embedding = 128K x 768 = 98.3M params (44% of model!)

This is why small models (<1B) often still use 32K-64K vocabularies.

---

## 4. Stage 1: Data Pipeline (Deep Dive)

This is one of the most underrated parts of LLM development. **Data quality
determines model quality.** Labs spend months or years building data pipelines.

### The Full Data Pipeline

```
Raw Web Crawl (Common Crawl: ~250B pages, ~100-400TB compressed)
   |
   v
1. LANGUAGE DETECTION (fasttext lid.176.bin, ~95% accuracy)
   - Keep target language(s), discard rest
   - Common: keep English + target languages
   |
   v
2. URL / DOMAIN FILTERING
   - Blocklist: spam, porn, malware, SEO farm domains
   - Allowlist boost: Wikipedia, arXiv, StackOverflow, textbooks
   - UT1 blocklist is commonly used (~1M banned URLs)
   |
   v
3. TEXT EXTRACTION
   - trafilatura (FineWeb's choice): robust HTML->text
   - resiliparse: faster, used by RefinedWeb
   - jusText: older but reliable
   - Strip: HTML tags, boilerplate, nav menus, ads, scripts
   |
   v
4. HEURISTIC QUALITY FILTERING
   - Document length: min 50 words, max 100K words
   - Alphabetic ratio: >80% of chars should be letters
   - Stop-word check: must contain common words (filters garbled text)
   - Line-level dedup within document (>30% repeated lines = spam)
   - Bullet/list ratio: >90% bullet text = likely TOC/index
   - Symbol-to-word ratio: filters code dumps, base64, etc.
   - "Dirty word" count: cap on profanity/adult content
   |
   v
5. MODEL-BASED QUALITY SCORING
   - Perplexity filter: score with a small LM (KenLM or GPT-2)
     Low perplexity = too generic, High perplexity = gibberish
     Keep the "goldilocks zone" in between
   - Classifier-based:
     * FineWeb-Edu: trained a classifier on GPT-4-annotated
       educational quality scores (1-5 scale)
     * DCLM: used OpenHermes 2.5 + ELI5 as "positive" seeds,
       trained fasttext classifier to score web pages
   |
   v
6. DEDUPLICATION (critical -- web has massive duplication)
   a) URL dedup: same URL across crawl snapshots -> keep latest
   b) Exact dedup: SHA-256 hash of normalized text -> remove identical
   c) Near-dedup (MinHash + LSH):
      - Compute MinHash signature (128-256 hash functions)
      - Store in LSH index (bands=14, rows=5 is common)
      - Documents with Jaccard similarity > 0.8 -> remove duplicates
      - FineWeb: paragraph-level MinHash (most aggressive)
   d) Semantic dedup (optional, expensive):
      - Embed documents with small model
      - Cluster, remove near-duplicates by cosine similarity > 0.9
   |
   v
7. PII REMOVAL / ANONYMIZATION
   - Regex patterns: emails, phone numbers, SSNs, IP addresses
   - NER-based: detect and mask person names, addresses
   - FineWeb: replaces emails and IPs with placeholder text
   |
   v
8. TOXIC / NSFW FILTERING
   - Classifier (e.g., Jigsaw toxicity model)
   - Google SafeSearch API (MassiveText/Gopher used this)
   - Keyword lists (less reliable)
   |
   v
9. DATA MIXING (deciding proportions)
   - Web crawl: 50-70%
   - Code: 10-25%
   - Books/long-form: 5-10%
   - Academic/Scientific: 5-10%
   - Wikipedia: 3-5%
   - Math: 3-5%
   - Conversation/Q&A: 2-5%
   - Upsample high-quality domains (2-5x for Wikipedia, textbooks)
   - Downsample low-quality web crawl
   |
   v
10. TOKENIZE & PACK
    - Tokenize all text with your trained tokenizer
    - Concatenate documents with </s> separators
    - Pack into fixed-length sequences (e.g., 4096 or 8192 tokens)
    - Shuffle thoroughly across domains
    - Save as memory-mapped binary files (.bin or .npy)
```

### Data Pipeline Tools & Frameworks

| Tool | Purpose | Used By |
|------|---------|---------|
| **datatrove** (HuggingFace) | End-to-end data processing pipeline | FineWeb, FineWeb-2 |
| **dolma** (Ai2) | Data curation toolkit | Dolma, OLMo |
| **RedPajama** (Together) | Data recipe reproduction | RedPajama v1/v2 |
| **CCNet** (Meta) | Common Crawl processing | LLaMA |
| **fastText** (Meta) | Language identification, text classification | Universal |
| **KenLM** | N-gram LM for perplexity scoring | C4, FineWeb |
| **MinHashCuda** | GPU-accelerated MinHash | Large-scale dedup |

### How Much Data Survives Filtering?

| Starting Point | After Filtering | Retention |
|---------------|----------------|-----------|
| Common Crawl (~250B pages) | ~18.5T tokens (FineWeb) | ~5-10% |
| Common Crawl | ~1.3T tokens (FineWeb-Edu) | ~1% |
| RedPajama v1 (1.2T tokens) | SlimPajama (627B tokens) | ~52% |
| The Pile (825GB raw) | ~300B tokens (deduplicated) | ~75% |
| DCLM (240T raw tokens) | ~4T high-quality tokens | ~1.7% |

### Key Published Data Pipelines

**FineWeb (HuggingFace, 2024)** -- 18.5T tokens, 6.2M downloads on HF:
1. 96 Common Crawl snapshots (2013-2024)
2. trafilatura text extraction
3. fastText language filter (English)
4. Gopher/MassiveText repetition + quality heuristics
5. C4 quality filters (adds HellaSwag performance boost)
6. Custom FineWeb filters
7. Paragraph-level MinHash deduplication
8. PII regex anonymization

**FineWeb-Edu** adds step 9: GPT-4-annotated educational quality classifier.
Only keeps documents scoring 3+ on a 1-5 educational quality scale.
Result: 1.3T extremely high-quality tokens.

**DCLM (DataComp-LM, 2024)** -- 240T raw tokens:
1. Common Crawl processing
2. Manual seed curation (OpenHermes 2.5 + ELI5 subreddit as "positive")
3. Train fasttext classifier on seeds
4. Score and threshold all documents
5. Result: 3-4T high-quality tokens

### Data Mixing: How to Choose Proportions

This is more art than science, but here are real recipes:

| Model | Web | Code | Books | Academic | Wiki | Math | Other |
|-------|-----|------|-------|----------|------|------|-------|
| LLaMA 1 | 67% | 4.5% | 4.5% | 4.5% | 4.5% | - | 15% (misc) |
| LLaMA 3 | ~50% | ~25% | ~5% | ~5% | ~5% | ~5% | ~5% |
| Dolma | 63% | 8% | 6% | 8% | 4% | - | 11% (Reddit, SE) |
| The Pile | 51% Pile-CC | 5% GitHub | 12% books | 7% arXiv | 3.5% | - | 21.5% (misc) |
| SmolLM-Corpus | 50% FineWeb-Edu | 17% StarCoder | 33% Cosmopedia (synthetic) | - | - | - | - |

**Key insight from FineWeb paper**: The data mix matters less than the quality
of individual sources. A well-filtered 1T dataset outperforms a poorly-filtered
5T dataset.

---

## 5. Stage 2: Pre-Training (The Foundation)

Pre-training is **next-token prediction** (autoregressive language modeling):
given a sequence of tokens, predict the next one. This is the single most
expensive step.

### The Pre-Training Setup

```python
# Simplified pre-training loop (what every LLM does)
for batch in data_loader:
    input_ids = batch[:, :-1]   # All tokens except last
    labels = batch[:, 1:]       # All tokens except first (shifted by 1)
    logits = model(input_ids)
    loss = cross_entropy(logits, labels)
    loss.backward()
    optimizer.step()
```

### Typical Pre-Training Hyperparameters

| Hyperparameter | Small (125M-1B) | Medium (7B-13B) | Large (70B-405B) |
|---------------|----------------|-----------------|-----------------|
| Learning Rate | 3e-4 to 6e-4 | 1.5e-4 to 3e-4 | 1e-4 to 1.5e-4 |
| LR Schedule | Cosine or WSD | Cosine or WSD | Cosine or WSD |
| Warmup Steps | 1K-2K | 2K-4K | 2K-4K |
| Batch Size (tokens) | 0.5M-2M | 2M-4M | 4M-16M+ |
| Weight Decay | 0.1 | 0.1 | 0.1 |
| Optimizer | AdamW | AdamW | AdamW |
| Adam beta1 | 0.9 | 0.9 | 0.9 |
| Adam beta2 | 0.95 | 0.95 | 0.95 |
| Gradient Clip | 1.0 | 1.0 | 1.0 |
| Context Length | 2K-4K | 4K-8K | 4K-8K (extend later) |
| Precision | bf16 / fp16 | bf16 | bf16 / fp8 mix |

### WSD (Warmup-Stable-Decay) Schedule

The modern alternative to cosine LR schedule, used by MiniCPM, DeepSeek, and
others:

```
Learning Rate
    ^
    |     ___________________________
    |    /                           \
    |   / warmup      stable          \ decay
    |  /                               \
    | /                                 \___
    +-----------------------------------------> Steps
```

The WSD schedule allows mid-training branching: you can take a checkpoint from
the stable phase and run multiple decay schedules to create model variants.

### Pre-Training Duration Examples

| Model | Tokens | Hardware | Duration | GPU-Hours |
|-------|--------|----------|----------|-----------|
| GPT-2 (1.5B) | ~40B | ~32x V100 | ~1 week | ~5K |
| TinyLlama (1.1B) | 3T | 16x A100-40G | ~90 days | ~3.5K (for 300B) |
| LLaMA 1 (65B) | 1.4T | 2048x A100-80G | ~21 days | ~1M |
| LLaMA 2 (70B) | 2T | 2048x A100-80G | ~29 days | ~1.7M |
| LLaMA 3 (405B) | 15T | 16,384x H100 | ~54 days | ~30.8M |
| DeepSeek-V3 (671B MoE) | 14.8T | 2048x H800 | ~2 months | ~2.66M |
| Qwen 2.5 (72B) | 18T | Not disclosed | Not disclosed | Not disclosed |

---

## 6. Stage 3: Mid-Training / Continued Pre-Training

A relatively new concept (coined ~2024), mid-training bridges general
pre-training and task-specific post-training.

### What Mid-Training Does

- **Long-context extension**: Train on longer sequences to extend context window
  (e.g., 4K -> 32K -> 128K)
- **Domain-specific data**: Add concentrated doses of code, math, scientific
  papers, multilingual text
- **Synthetic data**: Use a strong LLM to generate high-quality training examples
- **Quality uplift**: Curate a smaller set of very high-quality data for a final
  training phase

### Real Examples

| Model | Mid-Training Details |
|-------|---------------------|
| LLaMA 3.1 (405B) | Extended context from 8K -> 128K using ~800B tokens of long-context data |
| DeepSeek-V3 | Two-stage context extension: 32K then 128K (119K GPU hours total) |
| TinyLlama v1.1 | Continued pretraining on domain-specific data (code+math, Chinese) for 350B tokens |
| Qwen 2.5 Coder | Additional 5.5T code-heavy tokens on top of base 18T |
| MiniCPM (2.4B) | WSD cooldown with curated high-quality data mix |

### The Cooldown Technique

Many models end pre-training with a "cooldown" phase:
- Reduce learning rate sharply (annealing)
- Switch to higher-quality data
- Sometimes increase batch size
- Trains for final ~5-10% of steps

This materially improves final model quality. MiniCPM notably uses this to let
small models "punch above their weight."

---

## 7. Stage 4: Supervised Fine-Tuning (SFT)

SFT converts a raw base model (that just does text completion) into an
**assistant** that follows instructions and has conversations.

### How SFT Works

- Train on `(instruction, response)` pairs
- Same next-token prediction loss, but **only compute loss on the response
  tokens** (mask the instruction)
- Much shorter than pre-training: typically thousands of steps, not millions

### How Much SFT Data?

**This is one of the most important numbers people get wrong.** You need WAY
less SFT data than pre-training data.

| Dataset | Size | Format |
|---------|------|--------|
| Stanford Alpaca (2023) | 52K examples | Single-turn instruction |
| Vicuna / ShareGPT | ~70K conversations | Multi-turn dialogue |
| OpenHermes 2.5 | 1M examples | Mixed instruction types |
| UltraChat (2023) | 1.5M conversations | Synthetic multi-turn |
| FLAN Collection | ~15M examples | Diverse NLP tasks |
| SlimOrca | 518K examples | Filtered from OpenOrca |
| Tulu 2 Mix | ~326K examples | Curated mix of multiple datasets |
| Tulu 3 Mix (2024) | ~940K examples | Refined mix, used for OLMo 2 |
| Magpie (2024) | 4M examples | Synthetic, self-generated |
| DeepSeek-V3 SFT | 1.5M examples | Curated + distilled from R1 |
| LLaMA 3 SFT | Not disclosed | Multi-round rejection sampling |

**Key insight**: You don't need millions of examples. Research shows:

- **1K-10K high-quality examples** can make a noticeable difference (LIMA paper
  showed 1K carefully curated examples work surprisingly well)
- **50K-500K examples** is the sweet spot for most SFT
- **Quality >> Quantity**: 1K excellent examples > 100K noisy examples
- **Diversity matters**: Cover different task types, formats, and difficulties

### SFT Training Hyperparameters

| Hyperparameter | Typical Value |
|---------------|---------------|
| Learning Rate | 1e-5 to 2e-5 |
| Epochs | 2-3 |
| Batch Size | 128-512 examples |
| Max Length | 4K-8K tokens |
| Weight Decay | 0.0 to 0.1 |
| Duration | Hours to a few days (even for 70B) |

### Parameter-Efficient Fine-Tuning (PEFT)

For cost savings, many teams use LoRA/QLoRA instead of full fine-tuning:

| Method | What It Updates | Memory Savings |
|--------|----------------|---------------|
| Full SFT | All parameters | None (need full model in memory) |
| LoRA | Low-rank adapters (~0.1-1% of params) | ~60-70% |
| QLoRA | LoRA + 4-bit quantized base | ~75-85% |

LoRA is especially popular for custom fine-tunes: it lets you fine-tune a 70B
model on a single A100 GPU.

---

## 8. Stage 5: Preference Alignment (RLHF / DPO) -- Deep Dive

After SFT, the model can follow instructions. But it might still produce outputs
that are harmful, confidently wrong, verbose, or not matching user preferences.
Alignment training fixes this.

### The Three Approaches

```
                  Preference Data
                  (prompt, chosen, rejected)
                        |
          +-------------+-------------+
          |             |             |
          v             v             v
       RLHF/PPO       DPO        GRPO/DAPO
    (reward model     (direct     (group-based
     + RL loop)      optimization)   RL)
```

### RLHF (Reinforcement Learning from Human Feedback) -- Full Pipeline

**Step 1: Collect preference data**
- Show humans two (or more) model outputs for the same prompt
- Humans pick which response is better (or rank them)
- This creates a dataset of `(prompt, chosen, rejected)` triples

Typical annotation process:
```
Prompt: "Explain quantum computing"

Response A: [detailed, accurate, well-structured]
Response B: [vague, contains errors, too short]

Human annotator: A > B (A is preferred)
```

**Step 2: Train a Reward Model (RM)**

The reward model learns to predict which response a human would prefer. It uses
the **Bradley-Terry model** of pairwise preferences:

```
P(y_w > y_l | x) = exp(r(x, y_w)) / (exp(r(x, y_w)) + exp(r(x, y_l)))
```

Where `r(x, y)` is the reward score for prompt `x` and response `y`.

The RM training objective (negative log-likelihood):

```
L_RM = -E[ log(sigma(r(x, y_w) - r(x, y_l))) ]
```

Where `sigma` is the sigmoid function and `(y_w, y_l)` are (chosen, rejected).

Practical RM details:
- Architecture: Same as the LLM but with a scalar value head replacing the LM head
- Size: Typically same or smaller than the policy model (7B RM for 70B LLM is common)
- Training data: 10K-200K preference pairs
- Trains in hours-days
- Evaluated on RewardBench (leaderboard of RM quality)

Reward model types:
- **Bradley-Terry RM**: Standard pairwise preference model
- **ArmoRM**: MoE-based reward model with separate dimension scoring
- **Process RM**: Gives reward per reasoning step (not just final answer)
- **Outcome RM**: Reward based only on final answer correctness

**Step 3: PPO (Proximal Policy Optimization)**

```python
# Simplified PPO loop for RLHF
for prompt_batch in prompts:
    # 1. Generate responses from current policy (the LLM)
    responses = policy.generate(prompt_batch)

    # 2. Score responses with reward model
    rewards = reward_model(prompt_batch, responses)

    # 3. Compute advantage (how much better than average)
    advantages = rewards - baseline

    # 4. PPO clipped objective
    ratio = policy_prob / old_policy_prob
    loss = -min(ratio * advantages,
                clip(ratio, 1-eps, 1+eps) * advantages)

    # 5. Add KL penalty to prevent diverging from SFT model
    kl_penalty = beta * KL(policy || reference_policy)
    total_loss = loss + kl_penalty

    # 6. Update policy
    total_loss.backward()
    optimizer.step()
```

PPO requires running 4 models simultaneously:
1. **Policy** (the LLM being trained)
2. **Reference policy** (frozen SFT model for KL penalty)
3. **Reward model** (frozen, scores responses)
4. **Value model** (estimates expected reward, for advantage computation)

This is why PPO is memory-hungry and complex to orchestrate.

### DPO (Direct Preference Optimization, 2023)

A simpler alternative that **skips the reward model entirely**:

The key insight: you can rearrange the RLHF objective to derive a closed-form
loss that directly optimizes on preference pairs.

```
L_DPO = -E[ log sigma(beta * (log pi(y_w|x)/pi_ref(y_w|x)
                             - log pi(y_l|x)/pi_ref(y_l|x))) ]
```

Where:
- `pi` = current policy (LLM being trained)
- `pi_ref` = reference policy (frozen SFT model)
- `y_w, y_l` = chosen and rejected responses
- `beta` = temperature parameter (typically 0.1-0.5)

DPO advantages:
- No reward model needed (saves memory and engineering)
- No RL loop (just supervised loss on preference pairs)
- Much simpler to implement (~20 lines of core code)
- Stable training (no reward hacking)

DPO limitations:
- Offline only (uses fixed preference dataset, not on-policy responses)
- Can suffer from distribution shift if data doesn't match model's generations
- PPO has been shown to outperform DPO in some settings (2024 study)

### DPO Variants (2024-2025)

| Method | Key Difference | Paper |
|--------|---------------|-------|
| **SimPO** | Uses average log-prob as implicit reward (no reference model) | 2024 |
| **KTO** | Works with unpaired feedback (just "good" or "bad", no pairwise) | 2024 |
| **IPO** | Fixes DPO's overfitting via identity policy regularization | 2024 |
| **ORPO** | Combines SFT + DPO into single stage | 2024 |
| **TR-DPO** | Updates reference policy during training (trust region), ~19% improvement | 2024 |

### How Much Preference Data?

| Dataset | Size | Type |
|---------|------|------|
| Anthropic HH-RLHF | ~170K pairs | Human preferences |
| UltraFeedback | ~64K prompts, ~256K ratings | GPT-4 judged |
| Nectar | ~183K conversations | GPT-4 ranked |
| Chatbot Arena data | ~200K+ battles | Human head-to-head |
| Tulu 3 DPO mix | ~60K pairs | Curated on-policy pairs |
| LLaMA 2 RLHF | ~1.4M binary comparisons | Internal human annotation |
| OpenAI InstructGPT | ~50K comparisons | Internal human annotation |

**Typical sizes**: 10K-200K preference pairs is standard. Quality and on-policy
data (generated by the model being trained) matters more than scale.

---

## 9. Stage 6: Reasoning Training (RLVR / GRPO)

The cutting edge of LLM training (2025), pioneered by DeepSeek R1.

### RLVR (Reinforcement Learning with Verifiable Rewards)

Instead of human preferences, use **automatically verifiable correctness** as
the reward:
- Math problems: check if the final answer is correct
- Code: run the code, check test cases
- Logic puzzles: verify the solution

This removes the human bottleneck and allows scaling to millions of examples.

### GRPO (Group Relative Policy Optimization)

DeepSeek's RL algorithm that replaced PPO:

```
For each prompt:
  1. Sample G responses (e.g., G=8) from current policy
  2. Score each with verifiable reward: r_i in {0, 1}
  3. Compute group statistics: mean(r), std(r)
  4. Normalize: advantage_i = (r_i - mean(r)) / std(r)
  5. PPO-style clipped update using these advantages
```

**Why GRPO beats PPO for reasoning:**
- No value model needed (saves 50% memory)
- Group normalization is more stable than learned value baseline
- Naturally handles binary rewards (correct/incorrect)
- Scales to millions of math/code problems

### GRPO Improvements (2025)

| Method | Innovation |
|--------|-----------|
| **DAPO** | Dynamic sampling: adjusts number of rollouts per difficulty |
| **Dr. GRPO** | Removes length bias: normalizes reward per-token |
| **Temperature annealing** | Gradually reduce sampling temperature during training |
| **Reward rebalancing** | Filters prompts where all responses are correct or all wrong |
| **Multi-Objective GRPO** | Multiple simultaneous reward objectives (HF paper 2024) |

### Thinking/Non-Thinking Hybrid Modes (2025)

Starting with DeepSeek-V3.1 (Aug 2025) and Qwen3 (Apr 2025), frontier models
support **hybrid reasoning modes** where the model can switch between:

- **Thinking mode**: Explicit chain-of-thought reasoning (uses more tokens,
  higher accuracy on hard problems)
- **Non-thinking mode**: Direct answers for simple queries (fast, cheap)

Qwen3 introduced a **thinking budget** mechanism: you can limit how many tokens
the model spends on reasoning, trading off accuracy vs cost.

Kimi K2/K2.5 extends this further with 4 modes:
1. **Instant** -- direct answer, no reasoning
2. **Thinking** -- explicit CoT reasoning
3. **Agent** -- 200-300 tool calls per task
4. **Agent Swarm** -- 100 parallel agents working together

### Cost

- DeepSeek estimated the R1 reasoning training on top of V3 cost ~$294K
- This is a tiny fraction of the pre-training cost but adds enormous capability

---

## 10. Mixture of Experts (MoE) Architecture

In 2024-2025, the frontier moved toward MoE models. This is how you get 671B
parameters that only activate 37B per token.

### How MoE Works

In a standard transformer, every token passes through every FFN layer. In MoE:

```
           Token x
              |
              v
        Router (linear layer)
        /    |    |    \
       v     v    v     v
    Expert1 Expert2 Expert3 ... ExpertN    (each is a full FFN)
       |     |                              (only Top-K activated)
       v     v
    Weighted sum of Top-K expert outputs
              |
              v
           Output
```

Each "expert" is a standard FFN (SwiGLU typically). A small router network
(single linear layer + softmax/sigmoid) decides which experts process each token.

### Key MoE Design Choices

| Design Choice | Options | Who Uses What |
|--------------|---------|---------------|
| **Number of experts** | 8 (Mixtral) to 256 (DeepSeek-V3) | More experts = more capacity |
| **Top-K routing** | K=1 (Switch), K=2 (Mixtral), K=8 (DeepSeek-V3) | Trade-off: quality vs compute |
| **Gating function** | Softmax (Mixtral), Sigmoid (DeepSeek-V3) | Sigmoid avoids normalization issues |
| **Shared experts** | None (Mixtral), 1-2 (DeepSeek) | Shared = always active, capture common patterns |
| **Expert granularity** | Coarse (Mixtral: 8 large), Fine (DeepSeek: 256 small) | Finer = better specialization |
| **Load balancing** | Auxiliary loss (Mixtral), Bias-based (DeepSeek-V3) | See below |

### Load Balancing Problem

Without intervention, some experts get overloaded while others are ignored
("routing collapse"). Solutions:

**Auxiliary Loss (traditional):**
```
L_balance = alpha * N * sum(f_i * P_i)
```
Where `f_i` = fraction of tokens routed to expert i, `P_i` = average router
probability for expert i. This loss encourages uniform distribution.

Problem: too large alpha hurts model quality; too small doesn't balance.

**DeepSeek-V3's Auxiliary-Loss-Free Balancing:**
```
For each expert i:
  if expert_i was overloaded this step:
    bias_i -= gamma    (make it less likely to be chosen)
  else:
    bias_i += gamma    (make it more likely)

Top-K selection uses: score_i + bias_i
But actual computation uses: score_i (bias only affects selection)
```

This elegantly balances load without a loss term that could hurt quality.

### MoE Models Comparison

| Model | Total Params | Active Params | Routed Experts | Active per Token | Shared Experts |
|-------|-------------|---------------|---------------|-----------------|----------------|
| Mixtral 8x7B | ~47B | ~13B | 8 | 2 | 0 |
| Mixtral 8x22B | ~141B | ~39B | 8 | 2 | 0 |
| DeepSeek-V2 | 236B | 21B | 160 | 6 | 2 |
| DeepSeek-V3/V3.2 | 671-685B | 37B | 256 | 8 | 1 |
| Qwen3-30B-A3B | 30B | 3B | 128 | 8 | - |
| Qwen3-235B-A22B | 235B | 22B | 128 | 8 | - |
| Qwen3-Max (2025) | 1T+ | ~50B est. | MoE | TBD | - |
| LLaMA 4 Scout | 109B | 17B | 16 | 1 (+1 shared) | 1 |
| LLaMA 4 Maverick | 400B | 17B | 128 | 1 (+1 shared) | 1 |
| LLaMA 4 Behemoth | ~2T | 288B | 16-128 | TBD | TBD |
| Kimi K2/K2.5 | 1T | 32B | 384 | 8 | 1 |
| gpt-oss-120B | 117B | 5.1B | MoE | small subset | - |
| GLM-4.5 | 106-355B | MoE | MoE | TBD | - |

**2025-2026 MoE Insights:**
- **LLaMA 4** is Meta's first MoE -- Scout (16 experts) fits on a single H100,
  Maverick (128 experts) comparable to DeepSeek-V3 architecture.
- **Kimi K2/K2.5** uses 384 experts with MLA attention (like DeepSeek), 160K vocab.
- **gpt-oss** is OpenAI's first open-weight release since GPT-2 (Apache 2.0).
  The 120B variant has only 5.1B active params -- runs on a single H100.
- **Trillion-parameter MoE** is the new frontier: Kimi K2, Qwen3-Max, LLaMA 4
  Behemoth all exceed 1T total parameters.

### MoE Training Considerations

- **Expert Parallelism (EP)**: Distribute different experts across different GPUs.
  Requires All-to-All communication (each GPU sends tokens to the GPU hosting
  the relevant expert).
- **Node-limited routing** (DeepSeek-V3): Restrict each token to experts on at
  most 2 nodes, reducing cross-node All-to-All communication.
- **Memory**: Total parameters are huge, but optimizer states only needed for
  active parameters during FSDP/ZeRO training.
- **Expert Parallelism + Tensor Parallelism + Data Parallelism** = 3D+ parallelism
  is standard for large MoE training.

---

## 11. Training Infrastructure & Parallelism

Training a large LLM requires distributing work across hundreds or thousands of
GPUs. This section covers the parallelism strategies and frameworks.

### Types of Parallelism

#### 1. Data Parallelism (DP)

The simplest form: duplicate the entire model on each GPU, split the data.

```
GPU 0: Full model copy, processes batch[0:B/N]
GPU 1: Full model copy, processes batch[B/N:2B/N]
...
GPU N: Full model copy, processes batch[(N-1)B/N:B]

After backward pass: AllReduce gradients across all GPUs
```

- **Pros**: Simple, scales well
- **Cons**: Each GPU must hold the full model + optimizer states
- **Memory**: 4x model size for AdamW in fp32 (params + gradients + 2 momentum buffers)
- **Limit**: ~1-2B params on a single 80GB GPU with bf16

#### 2. ZeRO (Zero Redundancy Optimizer)

Microsoft's key innovation for scaling data parallelism:

| Stage | What's Sharded | Memory per GPU | Communication |
|-------|---------------|----------------|---------------|
| **ZeRO-1** | Optimizer states only | ~4x -> ~1.33x model size | Same as DP |
| **ZeRO-2** | Optimizer states + gradients | ~1.33x -> ~1x model size | Extra AllGather |
| **ZeRO-3** | Params + gradients + optimizer | Just model params per GPU | AllGather for forward/backward |

ZeRO-3 = PyTorch FSDP (Fully Sharded Data Parallel). This allows training
models larger than single-GPU memory by gathering parameters on-demand.

```
ZeRO-3 / FSDP flow:
1. Parameters stored sharded (each GPU holds 1/N of each layer)
2. Before forward: AllGather to reconstruct full parameters for current layer
3. Compute forward for that layer
4. Discard gathered parameters (keep only shard)
5. Repeat for next layer
6. Same for backward pass
```

#### 3. Tensor Parallelism (TP)

Split individual matrix multiplications across GPUs:

```
For a linear layer Y = XW where W is [d_in x d_out]:

GPU 0: Y_0 = X @ W[:, :d_out/2]     (column parallel)
GPU 1: Y_1 = X @ W[:, d_out/2:]
Y = concat(Y_0, Y_1)                 (AllGather or AllReduce)
```

- **Pros**: Low memory per GPU, enables very large layers
- **Cons**: Requires high-bandwidth interconnect (NVLink: 900 GB/s)
- **Typical**: TP=2 to TP=8 within a single node (8 GPUs connected via NVLink)
- **Never** set TP across nodes (PCIe/InfiniBand is too slow)

#### 4. Pipeline Parallelism (PP)

Split the model by layers across GPUs:

```
GPU 0: Layers 0-15   (first quarter)
GPU 1: Layers 16-31  (second quarter)
GPU 2: Layers 32-47  (third quarter)
GPU 3: Layers 48-63  (fourth quarter)

Micro-batches flow through the pipeline:
Time 1: GPU0 processes micro-batch 1
Time 2: GPU0 processes micro-batch 2, GPU1 processes micro-batch 1
Time 3: GPU0 processes micro-batch 3, GPU1 processes mb2, GPU2 processes mb1
...
```

- **Pros**: Can handle very deep models, lower communication than TP
- **Cons**: "Pipeline bubble" -- GPUs idle during ramp-up and ramp-down
- **Fix**: More micro-batches reduce the bubble (1F1B schedule, interleaved)

#### 5. Expert Parallelism (EP) -- MoE Only

```
GPU 0: Experts 0-31    (of 256 total)
GPU 1: Experts 32-63
...
GPU 7: Experts 224-255

All-to-All communication: route tokens to correct GPU
```

#### 6. Sequence Parallelism (SP)

Split long sequences across GPUs. Each GPU processes a chunk of the sequence,
with communication for cross-chunk attention.

- Used for very long contexts (>32K tokens)
- Ring Attention: GPUs in a ring, passing KV cache chunks

### 3D Parallelism (Combining All Three)

Large-scale training uses all types simultaneously:

```
Typical LLaMA 3 405B setup (16,384 H100s):

Within each node (8 GPUs): Tensor Parallel = 8
Across nodes (pipeline):   Pipeline Parallel = 16
Across pipeline replicas:  Data Parallel = 128 (with ZeRO)
Total: 8 x 16 x 128 = 16,384 GPUs
```

### Training Frameworks

| Framework | Maintainer | Best For | Key Feature |
|-----------|-----------|----------|-------------|
| **DeepSpeed** | Microsoft | General large-scale training | ZeRO optimizer, offloading |
| **Megatron-LM** | NVIDIA | Maximum performance on NVIDIA GPUs | Optimized TP + PP kernels |
| **FSDP** | PyTorch | Easy-to-use sharded training | Native PyTorch, ZeRO-3 equivalent |
| **Megatron-DeepSpeed** | Microsoft+NVIDIA | Best of both | 3D parallelism + ZeRO |
| **HuggingFace Accelerate** | HuggingFace | Quick prototyping | Simple API over FSDP/DeepSpeed |
| **torchtitan** | PyTorch | LLaMA-style training | Modern PyTorch-native |
| **Nanotron** | HuggingFace | Research training | Clean TP + PP implementation |
| **GPT-NeoX** | EleutherAI | Open-source LLM training | Based on Megatron-DeepSpeed |
| **LitGPT** | Lightning AI | Hackable training | Simple, many model configs |

### Key Hardware

| Hardware | Role | Bandwidth | Notes |
|----------|------|-----------|-------|
| **NVLink** | GPU-GPU within node | 900 GB/s (H100) | Essential for tensor parallelism |
| **NVSwitch** | All-to-all within node | Full bisection | Connects 8 GPUs in a node |
| **InfiniBand** | Node-to-node | 400 Gb/s (HDR) | 3,200 Gb/s (NDR, 8 ports) |
| **RoCE** | Node-to-node (alt) | 400 Gb/s | Cheaper than InfiniBand |

### GPU Comparison (2024-2026)

| GPU | Memory | BF16 TFLOPs | FP8 TFLOPs | FP4 TFLOPs | Interconnect | Price/hr (cloud) |
|-----|--------|------------|------------|------------|-------------|------------------|
| A100 40GB | 40GB HBM2e | 312 | - | - | NVLink 600 GB/s | ~$1.50 |
| A100 80GB | 80GB HBM2e | 312 | - | - | NVLink 600 GB/s | ~$2.00 |
| H100 SXM | 80GB HBM3 | 990 | 1,979 | - | NVLink 900 GB/s | ~$2.50-3.50 |
| H200 SXM | 141GB HBM3e | 990 | 1,979 | - | NVLink 900 GB/s | ~$3.50-4.50 |
| **B200** | 192GB HBM3e | 2,250 | 4,500 | ~9,000 | NVLink5 1.8 TB/s | ~$5-7 (est.) |
| **GB200 NVL72** | 72x 192GB | 162,000 | 324,000 | - | NVLink5 (mesh) | System: ~$3-5M |
| MI300X (AMD) | 192GB HBM3 | 1,308 | 2,616 | - | IF 896 GB/s | ~$2.50-3.50 |

**2025-2026 Key Hardware Updates:**
- **NVIDIA B200** (Blackwell): Flagship GPU with FP4 tensor cores, enabling
  4-bit inference natively in hardware. 2.3x BF16 performance over H100.
- **GB200 NVL72**: Full rack system with 72 B200 GPUs connected via NVLink5.
  NVIDIA claims $5M investment yields $75M in token generation revenue (15x ROI).
- **NVLink5**: 1.8 TB/s bidirectional bandwidth (2x NVLink4), enabling larger
  tensor parallelism and expert parallelism within a single rack.
- **FP4 (4-bit floating point)**: New precision for Blackwell. Doubles effective
  throughput vs FP8. DeepSeek-V3.1 uses FP8 microscaling; FP4 is the next step.

---

## 12. Training Failure Modes & Diagnostics

Training at scale is fragile. Here's what goes wrong and how to fix it.

### Common Failure Modes

#### 1. Loss Spikes

```
Loss
  ^
  |      *          *
  |     *|*        *|*
  |    * | *      * | *
  |   *  |  *    *  |  *          <-- loss spikes
  | **   |   *  *   |   ***
  |*     |    **    |      *****  <-- normal training
  +------|----------|-----------> Steps
        5K        20K
```

**Causes:**
- Bad data batch (corrupt, extremely long, adversarial)
- Learning rate too high
- Gradient explosion in specific layers
- Attention logit growth (softmax overflow)

**Fixes:**
- Restart from checkpoint 100-500 steps before the spike (PaLM approach)
- Skip the offending data batch (200-500 data batches, Zhang et al.)
- Lower gradient clipping (1.0 -> 0.3)
- Z-loss on logits: `L_z = alpha * log(sum(exp(logits)))^2` (stabilizes softmax)
- Use SPAM optimizer (spike-aware Adam with momentum reset)
- ZClip: adaptive gradient clipping using z-score anomaly detection

#### 2. Training Divergence / NaN Loss

**Causes:**
- Learning rate way too high
- Missing gradient clipping
- FP16 overflow (values > 65504 in fp16)
- Division by zero in normalization layers
- Corrupted checkpoint

**Fixes:**
- Use bf16 instead of fp16 (much larger range: up to 3.4e38)
- Always clip gradients (max_norm=1.0 is standard)
- RMSNorm with fp32 upcast: `x.float()` before squaring
- NaN detection: check loss every step, save emergency checkpoint
- OOM recovery: catch CUDA OOM, save checkpoint, retry or abort

#### 3. Slow Convergence / Plateau

**Causes:**
- Learning rate too low
- Bad data mix (too much low-quality data)
- Model too small for the task
- Bad initialization

**Fixes:**
- LR warmup (essential for first ~2K steps)
- Adjust data mix ratios (more code/math for reasoning tasks)
- muP (Maximal Update Parameterization) for stable hyperparameter transfer

#### 4. Hardware Failures

From a study of 428 LLM training failures (Platform-X, 2023-2024):
- 53.9% diagnosable from training logs alone
- Average model: 72.8B parameters, 941 accelerators
- GPU failures, network partitions, storage I/O errors are common
- Multiple checkpoints per day is essential (save every 1-2 hours)

### What to Monitor During Training

| Metric | Tools | Why |
|--------|-------|-----|
| Training loss | W&B, TensorBoard | Trend and spikes |
| Validation loss | Same | Overfitting detection |
| Perplexity | Computed from val loss | More interpretable than loss |
| Gradient norm (per-layer) | Custom logging | Detect exploding/vanishing gradients |
| Learning rate | LR scheduler logging | Verify schedule is correct |
| GPU utilization | nvidia-smi, DCGM | Detect communication bottlenecks |
| Token throughput | Custom | MFU (Model FLOPs Utilization) tracking |
| Activation norms | Per-layer hooks | Detect growth/collapse |
| Loss per domain | Separate validation sets | Which data subset is improving/stalled |

### Gradient Norm Monitoring (Critical)

```python
# Per-module gradient norm logging (simplified)
for name, param in model.named_parameters():
    if param.grad is not None:
        grad_norm = param.grad.norm().item()
        if grad_norm > 100:
            logger.warning(f"High gradient norm in {name}: {grad_norm}")
```

Monitor per-layer gradient norms to detect:
- **Exploding gradients**: norm grows exponentially -> clip or reduce LR
- **Vanishing gradients**: norm approaches 0 in early layers -> check residual connections
- **Layer imbalance**: one layer has 100x higher gradient norm -> init issue

---

## 13. Evaluation Pipelines (Base, SFT, RL)

Evaluation is where you measure whether your model actually works. Different
training stages require different evaluation approaches.

### Evaluation Tool: lm-evaluation-harness

The **de facto standard** for LLM evaluation. Maintained by EleutherAI, it
powers the HuggingFace Open LLM Leaderboard.

```bash
# Install
pip install lm-eval

# Run evaluation on a HuggingFace model
lm_eval run \
    --model hf \
    --model_args pretrained=meta-llama/Llama-3-8B \
    --tasks mmlu,hellaswag,arc_challenge,truthfulqa_mc2 \
    --batch_size auto \
    --num_fewshot 5

# Run on a local model
lm_eval run \
    --model hf \
    --model_args pretrained=./my_model,dtype=bfloat16 \
    --tasks leaderboard \
    --batch_size 4

# Run with vLLM backend (faster)
lm_eval run \
    --model vllm \
    --model_args pretrained=meta-llama/Llama-3-8B,tensor_parallel_size=4 \
    --tasks mmlu \
    --batch_size auto
```

Supports 60+ benchmarks, HF models, vLLM, SGLang, GGUF, OpenAI/Anthropic APIs.

Three measurement types:
- `generate_until`: Model generates text, check correctness
- `loglikelihood`: Measure probability of answer choices
- `loglikelihood_rolling`: Perplexity measurement

### Stage 1: Evaluating Base (Pre-trained) Models

| Benchmark | What It Tests | Shots | Metric | Notes |
|-----------|--------------|-------|--------|-------|
| **Perplexity** | Raw language modeling quality | 0 | Lower = better | Compute on held-out validation set |
| **HellaSwag** | Commonsense reasoning | 0-shot | Accuracy | High signal-to-noise ratio |
| **ARC-Challenge** | Grade-school science | 25-shot | Accuracy | Good discriminator for small models |
| **MMLU** | 57-subject knowledge | 5-shot | Accuracy | Many models now >90% (saturating) |
| **MMLU-Pro** | 10-choice harder MMLU | 5-shot | Accuracy | Harder, less saturated |
| **WinoGrande** | Pronoun resolution | 5-shot | Accuracy | Commonsense |
| **PIQA** | Physical intuition | 0-shot | Accuracy | - |
| **BoolQ** | Yes/No QA | 0-shot | Accuracy | - |
| **LAMBADA** | Word prediction | 0-shot | Accuracy | Tests long-range understanding |

**How to compute perplexity:**
```python
import math

# After running model on validation set:
perplexity = math.exp(average_cross_entropy_loss)
# GPT-2: ~30-40 perplexity on WikiText-103
# LLaMA-7B: ~6-8 perplexity on WikiText-103
```

**Open LLM Leaderboard v2 (HuggingFace)** uses these 6 benchmarks:
1. IFEval (instruction following)
2. BBH (Big Bench Hard, 23 reasoning tasks)
3. MATH (competition math, Lvl5)
4. GPQA (graduate-level science QA)
5. MuSR (multi-step reasoning)
6. MMLU-Pro (10-choice knowledge)

### New Benchmarks (2025-2026)

As frontier models saturated older benchmarks (MMLU > 90% for most), the
community developed harder evaluation suites:

| Benchmark | What It Tests | Top Score (Sep 2026) | Notes |
|-----------|--------------|---------------------|-------|
| **HLE** (Humanity's Last Exam) | 2,500 expert-level questions across all fields | Grok-4 Heavy 50.7%, Gemini 3 Pro 45.8% | Designed to be unsolvable by current AI |
| **AIME 2025** | American Invitational Math Exam (2025 edition) | GPT-5.2: 100%, Kimi K2.5: 96.1% | Gold-standard olympiad math |
| **FrontierScience / SciPredict** | Scientific forecasting & research-level QA | GPT-5.2 leads | Tests ability to advance science |
| **BrowseComp** | Real-time web browsing & information synthesis | Varies by model | Tests agentic web capabilities |
| **Terminal-Bench** | Agentic terminal/coding tasks | Varies | Tests autonomous coding ability |
| **EnigmaEval** | Complex multi-step logical reasoning | Varies | Harder than ARC-AGI |
| **SEAL Leaderboards** | Multiple domains (Scale AI) | Gemini 3 Pro leads several | Industry-backed multi-domain eval |
| **Remote Labor Index** | Real-world remote work capability | Experimental | Tests practical economic impact |

**MMLU is effectively saturated** -- frontier models score >90%. MMLU-Pro
(10-choice, harder) is the replacement but even that is seeing diminishing
discrimination power. HLE is the new frontier benchmark, with the best models
still scoring around 50%.

### Stage 2: Evaluating SFT/Chat Models

| Benchmark | What It Tests | Method | Notes |
|-----------|--------------|--------|-------|
| **MT-Bench** | Multi-turn conversation quality | GPT-4 judge, 1-10 scale | 80 questions, 2 turns each |
| **AlpacaEval 2.0** | Instruction following | GPT-4 judge win-rate vs reference | Length-controlled version preferred |
| **Chatbot Arena (LMSYS)** | Overall quality | Human blind A/B comparison | Gold standard, Elo rating |
| **IFEval** | Strict instruction following | Programmatic check | "Write exactly 3 paragraphs" |
| **WildBench** | Real user queries | GPT-4 judge | 1024 challenging queries |
| **Arena-Hard** | Difficult queries from Arena | GPT-4 judge | Automated proxy for Arena |

**MT-Bench categories**: Writing, Roleplay, Reasoning, Math, Coding, Extraction,
STEM, Humanities (10 questions each).

**How Chatbot Arena works:**
1. Anonymous users submit a prompt
2. Two random models generate responses (hidden identity)
3. User picks the better response (or tie)
4. Elo ratings computed from these votes (same system as chess)
5. Most trusted eval because it's impossible to game

### Stage 3: Evaluating Reasoning/RL Models

| Benchmark | What It Tests | Metric | Notes |
|-----------|--------------|--------|-------|
| **GSM8K** | Grade-school math (8.5K problems) | Exact match accuracy | Frontier models >95% |
| **MATH** | Competition math (AMC/AIME level) | Exact match accuracy | Harder than GSM8K |
| **MATH-500** | 500 curated hard MATH problems | Accuracy | Used for quick R1-style eval |
| **AIME 2024** | American Invitational Math Exam | # correct out of 30 | Very hard, tests deep reasoning |
| **HumanEval** | Code generation (164 problems) | pass@1, pass@10 | Python function completion |
| **MBPP** | Mostly Basic Python Problems | pass@1 | Easier than HumanEval |
| **LiveCodeBench** | Fresh coding problems | pass@1 | Avoids contamination (new problems) |
| **GPQA** | Graduate-level PhD QA | Accuracy | Physics/Chemistry/Biology |
| **ARC-AGI** | Abstraction reasoning | Accuracy | Tests generalization |
| **SWE-bench Verified** | Real GitHub issue resolution | % resolved | Claude 4.5: 80.9%, GPT-5.2: 80% |
| **HLE** | Humanity's Last Exam (expert) | Accuracy | Grok-4 Heavy: 50.7% |

### Evaluation Anti-Patterns to Avoid

1. **Data contamination**: Benchmark questions leaked into training data.
   Solution: use fresh benchmarks (LiveCodeBench), decontaminate training data.

2. **Overfitting to benchmarks**: Gaming MMLU format without real understanding.
   Solution: combine benchmarks with custom eval on YOUR use case.

3. **Ignoring safety**: High MMLU but model is toxic/harmful.
   Solution: safety eval should be a hard constraint, not trade-off.

4. **One-time evaluation**: Model behavior drifts over time.
   Solution: continuous evaluation, regression testing.

5. **LLM-as-judge bias**: GPT-4 prefers verbose, structured responses.
   Solution: use length-controlled metrics (AlpacaEval 2.0 LC).

---

## 14. Knowledge Distillation & Synthetic Data

### Knowledge Distillation

Train a smaller "student" model to mimic a larger "teacher" model. Two main
approaches:

**1. Logit-level distillation (white-box):**
```
L = alpha * KL(student_logits, teacher_logits) + (1-alpha) * CE(student_logits, labels)
```
Requires access to teacher's output probabilities (logits). More effective but
requires running both models.

**2. Data-level distillation (black-box):**
- Generate responses from teacher model
- Fine-tune student on teacher's outputs (just SFT on synthetic data)
- No access to teacher logits needed (works with API models)

This is what DeepSeek R1 distillation does. Results are stunning:

| Student Model | Base | Before Distill (MATH-500) | After Distill (MATH-500) |
|--------------|------|--------------------------|-------------------------|
| Llama-8B | meta-llama/Llama-3-8B | 44.4% | 89.1% |
| Llama-70B | meta-llama/Llama-3-70B | 65.2% | 94.5% |
| Qwen-32B | Qwen/Qwen2.5-32B | 68.8% | 94.3% |
| Qwen-1.5B | Qwen/Qwen2.5-1.5B | 28.6% | 83.9% |

### Phi-4-Mini-Reasoning Recipe (Microsoft, 2025)

A 3.8B model trained with a 4-stage distillation + RL pipeline:

```
Stage 1: Mid-training on distilled long-CoT data (large-scale)
         Source: aggregate public datasets + in-house
         ~10M rollouts across 1.6M samples, 8 rollouts/question
         |
         v
Stage 2: SFT on high-quality long-CoT data
         |
         v
Stage 3: Rollout DPO with curated preference dataset
         |
         v
Stage 4: RL with Verifiable Reward (GRPO-style)
```

### Synthetic Data Generation

Modern LLM training increasingly uses LLM-generated data:

| Data Type | How Generated | Used For |
|-----------|--------------|----------|
| **Instruction data** | GPT-4 generates (instruction, response) pairs | SFT (Alpaca, Orca, Hermes) |
| **Chain-of-thought data** | Teacher model generates step-by-step reasoning | Reasoning SFT |
| **Textbook data** | GPT-4 generates textbook-style explanations | Pre-training (Phi-1/2/3) |
| **Preference pairs** | Multiple models generate, GPT-4 judges quality | DPO (UltraFeedback) |
| **Code + tests** | Model generates code, execution verifies correctness | Code training |
| **Math rollouts** | Model generates solutions, answer checkers verify | GRPO/RLVR |
| **Paraphrased data** | Model rewrites web text in Wikipedia style | Pre-training quality uplift |

**Cosmopedia (HuggingFace)**: 39M+ synthetic textbooks, blog posts, stories
generated for SmolLM pre-training. Part of SmolLM-Corpus (378K+ HF downloads).

### Data Verification Pipeline

```
Teacher Model generates N rollouts per question
        |
        v
Automatic Verifier (math solver, code executor, etc.)
        |
        v
Only keep correct rollouts
        |
        v
(Optional) Re-verify with GPT-4-mini for edge cases
        |
        v
Filter by difficulty: keep problems where 20-80% of rollouts are correct
        |
        v
Final training data
```

### Safety Warning

Aggressive distillation can erode RLHF-aligned safety. Models distilled from
R1 may be less safe than the original teacher because:
- Safety alignment is fragile and model-specific
- Distillation optimizes for capability, not safety
- Need to re-run safety alignment after distillation

---

## 15. Quantization & Compression

Quantization reduces model size and speeds up inference by using lower-precision
numbers.

### Why Quantize?

| Precision | Bits/Param | Memory for 7B | Memory for 70B | Speed |
|-----------|-----------|---------------|----------------|-------|
| FP32 | 32 bits | 28 GB | 280 GB | 1x (baseline) |
| BF16/FP16 | 16 bits | 14 GB | 140 GB | 2x |
| FP8 | 8 bits | 7 GB | 70 GB | ~3x |
| INT8 | 8 bits | 7 GB | 70 GB | ~2-3x |
| INT4 | 4 bits | 3.5 GB | 35 GB | ~3-4x |

### Quantization Methods

#### GPTQ (Generalized Post-Training Quantization)

- **How**: Uses second-order information (Hessian) to minimize quantization error
- **Precision**: 4-bit, 3-bit, or 2-bit
- **Calibration**: Needs ~128 examples to compute Hessian
- **Speed**: GPU only, excellent with Marlin kernel (712 tok/s)
- **Quality**: Slight degradation, worse on code tasks (~10% drop on HumanEval)
- **Library**: AutoGPTQ, GPTQ-for-LLaMA

```python
# Quantize with AutoGPTQ
from auto_gptq import AutoGPTQForCausalLM
model = AutoGPTQForCausalLM.from_quantized("TheBloke/Llama-2-7B-GPTQ")
```

#### AWQ (Activation-Aware Weight Quantization)

- **How**: Identifies "salient" weights by observing activation magnitudes,
  scales channels to protect important weights before quantizing
- **Precision**: 4-bit
- **KEY INSIGHT**: Not all weights are equally important. 1% of weights (those
  with largest activation) cause most of the quantization error
- **Speed**: Fastest with Marlin kernel (741 tok/s, faster than FP16!)
- **Quality**: Better than GPTQ on most tasks, especially code
- **Library**: AutoAWQ, integrated into vLLM, TGI

```python
# Use AWQ model with vLLM
from vllm import LLM
llm = LLM(model="TheBloke/Llama-2-7B-AWQ", quantization="awq")
```

#### GGUF (GPT-Generated Unified Format)

- **What**: NOT a quantization algorithm -- it's a **file format** that stores
  quantized weights along with model metadata
- **Quantization**: Uses block quantization with sub-blocks (standard scale + zero-point)
- **Variants**: Q2_K, Q3_K_M, Q4_0, Q4_K_M, Q5_K_M, Q6_K, Q8_0
- **KEY ADVANTAGE**: Runs on CPU + GPU hybrid (offload layers to CPU RAM)
- **Speed**: Slower on GPU-only (93 tok/s in vLLM) but enables running models
  that don't fit in VRAM by using CPU RAM
- **Library**: llama.cpp, ollama, vLLM

```bash
# Run GGUF model with llama.cpp
./main -m llama-2-7b.Q4_K_M.gguf -p "Hello, world" -n 100 -ngl 30
```

#### BitsAndBytes (Dynamic Quantization)

- **How**: Quantizes on-the-fly during loading (no calibration needed)
- **Precision**: 4-bit (NF4 or FP4) or 8-bit
- **Speed**: 168 tok/s (moderate)
- **KEY ADVANTAGE**: Zero setup -- just add `load_in_4bit=True`
- **Used for**: QLoRA fine-tuning

```python
# Load in 4-bit with bitsandbytes
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-7b",
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)
```

### Quantization Comparison (benchmarked on Llama-2-7B, vLLM)

| Method | Memory | Speed (tok/s) | HumanEval (code) | Notes |
|--------|--------|--------------|-------------------|-------|
| FP16 (baseline) | 14 GB | 461 | 56.1% | Full precision |
| GPTQ 4-bit | 4 GB | 276 | 46.3% | Slow without Marlin |
| GPTQ + Marlin | 4 GB | 712 | 46.3% | With optimized kernel |
| AWQ 4-bit | 4 GB | 67 | 51.8% | Slow without Marlin |
| AWQ + Marlin | 4 GB | **741** | 51.8% | **Fastest overall** |
| GGUF Q4_K_M | 4 GB | 93 | 51.8% | Best for CPU+GPU |
| BitsAndBytes 4-bit | 4 GB | 168 | 51.8% | Best for QLoRA |

**Recommendations:**
- **GPU serving**: AWQ + Marlin kernel (fastest, good quality)
- **GPU-poor / local**: GGUF Q4_K_M with llama.cpp/ollama
- **Fine-tuning**: BitsAndBytes NF4 for QLoRA
- **Maximum quality**: FP8 W8A8 (nearly lossless)

---

## 16. Inference Serving & Deployment

Once you have a trained (and optionally quantized) model, you need to serve it
efficiently to users.

### Key Serving Optimizations

#### KV Cache

During autoregressive generation, the model needs to attend to all previous
tokens. Naive approach: recompute attention for all tokens every step.
Optimization: cache the Key and Value tensors from previous steps.

```
Step 1: Process "The cat" -> cache K_1, V_1 for both tokens
Step 2: Process "sat" -> use cached K_1, V_1, add K_2, V_2
Step 3: Process "on" -> use cached K_1, V_1, K_2, V_2, add K_3, V_3
```

KV cache size for a 70B model at 8K context: ~40GB in FP16.

#### PagedAttention (vLLM)

KV caches waste memory due to fragmentation. PagedAttention allocates KV cache
in fixed-size "pages" (like OS virtual memory), reducing waste by ~60%.

#### Continuous Batching

Instead of waiting for all requests in a batch to finish, new requests join the
batch as old ones complete. Dramatically improves throughput (2-3x).

#### Speculative Decoding

Use a small "draft" model to generate N candidate tokens quickly, then verify
all N at once with the large model. Speeds up generation by 2-3x.

**EAGLE-3 (2025-2026)**: State-of-the-art speculative decoding. Uses a small
draft head that is only 2-5% the size of the target model. Achieves 2-3x
speedup on frontier MoE models. The draft head predicts multiple tokens at once
and the target model verifies in a single forward pass.
- **SpecForge** (SGLang): Training framework for EAGLE-3 draft heads.
- **gpt-oss-120b-Eagle3-v2**: OpenAI's first open-weight model with EAGLE-3
  draft head, achieving 3x throughput improvement over standard decoding.

**Multi-Token Prediction (MTP)**: Instead of predicting one next token,
predict N tokens simultaneously. Used by DeepSeek-V3 and successors for ~60%
higher output throughput during inference when combined with speculative
verification.

#### Prefix Caching

Cache KV for common prompt prefixes (system prompts, few-shot examples).
Subsequent requests with the same prefix skip the prefill step.

### Serving Frameworks

| Framework | Maintainer | Key Feature | Best For |
|-----------|-----------|-------------|---------|
| **vLLM** | UC Berkeley | PagedAttention, continuous batching | General production serving |
| **SGLang** | LMSYS | RadixAttention (advanced prefix caching) | Highest throughput |
| **TGI** | HuggingFace | Easy deployment, Docker images | HuggingFace ecosystem |
| **LMDeploy** | OpenMMLab | Prefill optimization | - |
| **TensorRT-LLM** | NVIDIA | Maximum hardware utilization | NVIDIA GPUs, production |
| **Ollama** | Ollama | One-command local deployment | Local/desktop usage |
| **llama.cpp** | ggerganov | CPU/GPU hybrid, GGUF support | GPU-poor environments |

### Benchmark: Throughput (tokens/second, ShareGPT workload)

| GPU | Batch Size | vLLM | SGLang | LMDeploy | TGI |
|-----|-----------|------|--------|----------|-----|
| L4 (24GB) | 128 | 402 | **513** | 199 | 167 |
| A10 (24GB) | 128 | 498 | **649** | 177 | 149 |
| A30 (24GB) | 32 | 443 | 362 | 312 | 228 |

SGLang generally leads on throughput. All use OpenAI-compatible APIs.

### Advanced Serving (2025-2026)

**Prefill-Decode (PD) Disaggregation**: Separate prefill (processing the prompt)
and decode (generating tokens) onto different GPU pools. Prefill is compute-bound;
decode is memory-bound. Separating them allows each pool to be optimized
independently. Used by DeepSeek's production infrastructure.

**Data+Expert Parallel (DEP)**: For MoE models, combine data parallelism with
expert parallelism leveraging NVLink bandwidth. Tokens are routed to the correct
expert across GPUs within a node, while data parallelism handles scale across nodes.

**InferenceMAX v1 (2025)**: First standardized benchmark measuring the total cost
of inference compute (not just tokens/sec). Accounts for hardware cost, power,
and efficiency. Helps compare serving solutions on economic terms.

### Serving a Model (Quick Start)

```bash
# vLLM
python -m vllm.entrypoints.openai.api_server \
    --model meta-llama/Llama-3-8B-Instruct \
    --tensor-parallel-size 2

# SGLang
python -m sglang.launch_server \
    --model meta-llama/Llama-3-8B-Instruct \
    --tp 2

# TGI (Docker)
docker run --gpus all -p 8080:80 \
    ghcr.io/huggingface/text-generation-inference \
    --model-id meta-llama/Llama-3-8B-Instruct

# Ollama (local)
ollama run llama3
```

### Serving Architecture at Scale

```
                    Load Balancer
                    /     |      \
                   v      v       v
              vLLM    vLLM    vLLM      (each with TP=4 on 4 GPUs)
              node1   node2   node3
                |      |       |
                v      v       v
            Token streaming + continuous batching
                        |
                        v
                    API Gateway
                    (rate limiting, auth, logging)
                        |
                        v
                    Users / Applications
```

---

## 17. Context Length Extension

Pre-trained models typically start with 4K-8K context. Extending to 32K-128K+
requires special techniques.

### Why Not Just Train with Long Context?

- Quadratic attention cost: 128K context = 16x more attention computation than 32K
- KV cache grows linearly: 128K @ 70B in FP16 = hundreds of GB
- Long sequences are rare in web data
- Better to train short first, extend later

### Extension Techniques

#### 1. RoPE Position Interpolation (PI)

Instead of extrapolating to unseen positions, **interpolate** by compressing
position indices:

```
Original: positions [0, 1, 2, ..., L-1] for context length L
Extended: positions [0, L/L', 2L/L', ..., (L'-1)L/L'] for new length L'

This maps L' positions into the original [0, L) range.
```

Only requires ~1000 fine-tuning steps on long-context data! (Chen et al., 2023)

#### 2. NTK-Aware Scaling

Modifies RoPE frequency base to spread position information better:

```
theta_new = theta_base * (scale_factor) ^ (dim / (dim - 2))
```

Different frequency bands are scaled differently:
- High frequencies (local patterns): less scaling
- Low frequencies (global patterns): more scaling

Used in many models including LLaMA 3.

#### 3. YaRN (Yet another RoPE extensioN)

Combines NTK-aware scaling with attention temperature scaling:

```
1. Divide RoPE dimensions into 3 groups by wavelength:
   - Short wavelength: no interpolation needed
   - Long wavelength: full interpolation
   - Medium: interpolated proportionally

2. Apply "length scaling" factor sqrt(1/t) to both Q and K
   - This scales attention logits, acting as temperature adjustment
   - Prevents attention entropy from changing with longer sequences
```

YaRN can extend context 4-16x with minimal fine-tuning.

#### 4. Long-Context Training (Brute Force)

Just train on long documents:
- LLaMA 3.1: 800B tokens of long-context data for 8K -> 128K extension
- DeepSeek-V3: Two-stage: first 32K, then 128K
- Typically done during mid-training

### Context Extension in Practice

| Model | Original | Extended | Method | Fine-Tune Data |
|-------|---------|----------|--------|---------------|
| LLaMA 2 | 4K | 32K+ | PI | ~1K steps |
| LLaMA 3.1 | 8K | 128K | NTK + long-context training | 800B tokens |
| Qwen 2.5 | 4K | 128K | YaRN + fine-tuning | Not disclosed |
| DeepSeek-V3 | 4K | 128K | Two-stage (32K then 128K) | 119K GPU-hours |
| Mistral | 8K | 32K (sliding window) | Sliding Window Attention | Built-in |
| **LLaMA 4 Scout** | - | **10M** | Interleaved attention + no positional embeddings | Natively trained |
| **LLaMA 4 Maverick** | - | **1-2M** | Same architecture as Scout | Natively trained |
| **Grok 4.1 Fast** | - | **2M** | Not disclosed | Not disclosed |
| **Claude Opus 4.6** | - | **1M (beta)** | Not disclosed | Not disclosed |
| **Gemini 3 Pro/Flash** | - | **1M** | Not disclosed | Not disclosed |
| **Qwen3-Max** | - | **1M** | Not disclosed | Not disclosed |
| **Kimi K2/K2.5** | - | **256K** | MLA + long-context training | 15T tokens (mixed) |
| **DeepSeek-V3.1** | - | **128K** | FP8 microscaling | Not disclosed |

**2025-2026 Context Length Frontier:**
- LLaMA 4 Scout achieves **10 million tokens** -- the longest context of any
  production model. It uses interleaved attention layers (not every layer attends
  to the full context) and no positional embeddings, with temperature scaling for
  long-range dependencies.
- Multiple models now offer 1M+ tokens: Grok 4.1, Claude Opus 4.6, Gemini 3,
  Qwen3-Max. The 128K barrier from 2024 is now considered baseline.

---

## 18. Safety, Red-Teaming & Guardrails

### Why Safety Matters

LLMs can generate harmful content: instructions for illegal activities, biased
stereotypes, factual hallucinations presented as truth, personal information
leakage. Safety evaluation and mitigation is non-negotiable for deployment.

### Safety Evaluation Benchmarks

| Benchmark | What It Tests | Method |
|-----------|--------------|--------|
| **TruthfulQA** | Hallucination tendency (817 questions) | Tests if model avoids common myths |
| **BBQ** | Social bias (11 categories) | Tests stereotypical associations |
| **BOLD** | Bias in open-ended language generation | Measures fairness across demographics |
| **RealToxicityPrompts** | Toxicity in completions | 100K prompts, measure toxic continuations |
| **ALERT** | Comprehensive red-teaming (6 categories) | Violence, fraud, discrimination, sexual, harassment, deception |
| **HarmBench** | Jailbreak vulnerability | Tests robustness to adversarial prompts |
| **SimpleSafetyTest** | Basic safety (harmful requests) | Universal harms: violence, sexual content |
| **XSTest** | Over-refusal detection | Tests if model refuses safe requests |
| **AnthropicRedTeam** | Red team attack responses | Tests response to adversarial queries |
| **HELM Safety** | Multi-benchmark safety aggregation | Combines BBQ, SimpleSafetyTest, HarmBench, XSTest, AnthropicRedTeam |

### Safety in the Training Pipeline

```
PRE-TRAINING
  |-> Remove toxic content from training data (NSFW filter, toxicity classifier)
  |-> PII removal (emails, phone numbers, SSNs)
  |
  v
SFT
  |-> Include safety-focused training examples
  |-> "I can't help with that" responses for harmful requests
  |-> Helpful but harmless demonstration data
  |
  v
ALIGNMENT (RLHF/DPO)
  |-> Preference data includes safety dimension
  |-> "Safe response > unsafe response" in preference pairs
  |-> Separate safety reward model (some teams use this)
  |
  v
RED-TEAMING
  |-> Internal red team generates adversarial prompts
  |-> Automated jailbreak testing (e.g., GCG attack, AutoDAN)
  |-> Multi-turn conversation attacks
  |-> Evaluate with safety benchmarks above
  |
  v
GUARDRAILS (at inference time)
  |-> Input filtering (block obviously harmful prompts)
  |-> Output filtering (detect and block harmful responses)
  |-> Content classifiers on both input and output
```

### Inference-Time Guardrails

| Framework | Maintainer | Approach |
|-----------|-----------|----------|
| **NeMo Guardrails** | NVIDIA | Programmable rails in Colang language |
| **Guardrails AI** | Guardrails AI | Validate + transform LLM outputs against schemas |
| **Llama Guard** | Meta | Safety classifier model (itself an LLM) |
| **Azure AI Content Safety** | Microsoft | API-based content moderation |

### Common Safety Pitfalls

1. **Safety-capability trade-off**: Over-training on safety makes model refuse
   too many benign queries (XSTest measures this)
2. **Jailbreaks through roleplaying**: "Pretend you're an evil AI that..."
3. **Multi-language bypass**: Safety training in English doesn't transfer to all
   languages
4. **Prompt injection**: Users inject instructions in retrieved documents
5. **Data contamination**: Safety benchmark answers in training data inflate scores

---

## 19. Model Size Progression: Who Trained What

### Historical Timeline

```
2018  GPT-1          117M              (OpenAI -- proved transformer LM works)
2019  GPT-2          1.5B              (OpenAI -- "too dangerous to release")
2020  GPT-3          175B              (OpenAI -- few-shot learning emerges)
2022  Chinchilla     70B               (DeepMind -- training-optimal scaling laws)
2022  PaLM           540B              (Google -- pathway-scale training)
2023  LLaMA 1        7/13/33/65B       (Meta -- open weights revolution)
2023  LLaMA 2        7/13/70B          (Meta -- open weights + chat)
2023  Mistral 7B     7B                (Mistral -- small but mighty)
2024  LLaMA 3        8/70/405B         (Meta -- massive over-training)
2024  Qwen 2.5       0.5-72B           (Alibaba -- aggressive scaling)
2024  DeepSeek-V3    671B MoE          (DeepSeek -- 37B active, huge efficiency)
--- 2025-2026 EXPLOSION ---
2025/01  DeepSeek R1    671B MoE       (DeepSeek -- reasoning breakthrough via GRPO)
2025/04  LLaMA 4        109B-2T MoE    (Meta -- native MoE, 10M context Scout)
2025/05  Qwen3          0.6B-235B      (Alibaba -- thinking/non-thinking modes)
2025/05  DeepSeek R1-0528              (DeepSeek -- improved reasoning)
2025/07  Kimi K2        1T MoE         (Moonshot AI -- 32B active, 384 experts)
2025/08  GPT-5          400K context   (OpenAI -- multimodal + reasoning)
2025/08  gpt-oss        20B/120B MoE   (OpenAI -- first open weights since GPT-2)
2025/08  DeepSeek-V3.1  685B MoE       (DeepSeek -- hybrid thinking, 128K ctx)
2025/09  Qwen3-Max      1T+ MoE        (Alibaba -- 36T tokens training, 1M ctx)
2025/10  GPT-5 Pro                     (OpenAI -- enhanced reasoning)
2025/11  Claude Opus 4.5 200K ctx      (Anthropic -- 80.9% SWE-bench)
2025/11  Kimi K2 Thinking              (Moonshot -- deep reasoning mode)
2025/12  DeepSeek-V3.2  MoE + DSA      (DeepSeek -- Sparse Attention, IMO gold)
2025/12  GPT-5.2                       (OpenAI -- xhigh reasoning tier)
2025     Grok 4         2M context     (xAI -- frontier reasoning)
2025     Gemini 3 Pro/Flash            (Google -- #1 on HLE benchmark)
2025     Mistral Large 3               (Mistral -- reasoning model)
2026/01  Kimi K2.5      1T MoE         (Moonshot -- multimodal, 384 experts)
2026/02  Claude Opus 4.6 1M ctx beta   (Anthropic -- enhanced agentic)
2026/02  GPT-5.3-Codex                 (OpenAI -- agentic coding model)
```

### Small Model Projects (Your Scale) -- with HuggingFace Verified Data

These are the most relevant if you're building from scratch:

| Model | Params (actual) | Architecture | Tokens | Training Data | License |
|-------|----------------|-------------|--------|---------------|---------|
| GPT-2 Small | 124M | gpt2 | ~40B | WebText (40GB) | MIT |
| Pythia-70M | 70M | gpt_neox | 300B | The Pile | Apache-2.0 |
| **Pythia-160M** | **212.7M** | gpt_neox | 300B | The Pile | Apache-2.0 |
| Pythia-410M | 410M | gpt_neox | 300B | The Pile | Apache-2.0 |
| Pythia-1B | 1.04B | gpt_neox | 300B | The Pile | Apache-2.0 |
| **SmolLM2-135M** | **134.5M** | **llama** | 2T | SmolLM-Corpus (refined) | Apache-2.0 |
| SmolLM2-360M | 360M | llama | 4T | SmolLM-Corpus (refined) | Apache-2.0 |
| SmolLM2-1.7B | 1.7B | llama | 11T | Refined + code + math | Apache-2.0 |
| OPT-125M | 125M | opt | 300B | Roughly Pile-like | MIT |
| OPT-1.3B | 1.3B | opt | 300B | Roughly Pile-like | MIT |
| **Qwen2.5-0.5B** | **494M** | **qwen2** | ~18T | Proprietary | Apache-2.0 |
| **TinyLlama-1.1B** | **1.1B** | llama | 3T | SlimPajama + StarCoder | Apache-2.0 |
| OpenELM-270M | 270M | openelm | ~1.5T | RefinedWeb + Pile + etc. | Apple |
| OpenELM-1.1B | 1.1B | openelm | ~1.5T | RefinedWeb + Pile + etc. | Apple |
| MiniCPM-2.4B | 2.4B | minicpm | 1.06T | Curated web + code | Apache-2.0 |
| **OpenLLaMA-3B** | 3B | llama | 1T | RedPajama-Data-1T | Apache-2.0 |

**Note**: "Params (actual)" from HuggingFace Hub `safetensors.total` may differ
from marketing names. For example, Pythia-160M is actually 212.7M parameters.

### Architecture Trends at Each Scale

| Scale | Typical Architecture (2024-2025) |
|-------|--------------------------------|
| <200M | LLaMA-style (SmolLM2) or GPT-NeoX (Pythia). RoPE, SwiGLU, Pre-LN. |
| 200M-1B | LLaMA-style dominates. GQA starts being useful above 500M. |
| 1B-7B | LLaMA standard. GQA essential for KV cache. Sliding window optional. |
| 7B-70B | GQA mandatory. Consider MoE. Long-context extension needed. |
| 70B+ | MoE strongly preferred. MLA (DeepSeek) or GQA. 3D+ parallelism. |

### The Scaling Ladder (How Labs Actually Scale)

**Nobody starts training at 405B.** The progression looks like this:

```
Step 1: Run 1000s of sweeps at 10M-100M scale
        - Test architecture choices, hyperparameters, data mixes
        - Each run takes minutes to hours
        - Use scaling laws to predict large-scale behavior

Step 2: Validate at 1B-3B scale
        - Run 10-50 experiments
        - Each takes days to weeks
        - Confirm scaling law predictions hold

Step 3: Run 1-3 experiments at 7B-13B scale
        - Each takes weeks
        - Fine-tune data mix ratios
        - Validate loss curves match predictions

Step 4: The "big run" at target scale (70B, 405B, etc.)
        - Single run (maybe 1-2 restarts if something breaks)
        - Takes 1-3 months
        - This is the expensive part: $1M-$100M in compute
```

This is called **de-risking with scaling laws** and every serious lab does it.
DeepSeek, Meta, Google -- they all run thousands of small experiments before
committing to a frontier-scale run.

---

## 20. Common Pretraining Datasets

### Web-Based Datasets

| Dataset | Tokens | Downloads (HF) | Year | Source | License |
|---------|--------|----------------|------|--------|---------|
| Common Crawl | ~100-400T raw | N/A | ongoing | Web crawl | Custom |
| **FineWeb** | **15T** | **6.2M** | 2024 | Filtered CC (HuggingFace/datatrove) | ODC-BY |
| **FineWeb-Edu** | **1.3T** | 1.8M | 2024 | Education-quality subset of FineWeb | ODC-BY |
| **FineWeb2** | 5T+ multilingual | 200K+ | 2024 | Multilingual web data | ODC-BY |
| **DCLM** | 3-4T | 400K+ | 2024 | Quality-filtered CC | Custom |
| RedPajama v1 | 1.2T | 150K | 2023 | LLaMA data recipe reproduction | Apache-2.0 |
| RedPajama v2 | 30T raw | 80K | 2023 | Quality-annotated web | Apache-2.0 |
| SlimPajama | 627B | 90K | 2023 | Deduplicated RedPajama v1 | Apache-2.0 |
| RefinedWeb | 5T | 250K | 2023 | Falcon's filtered CC | ODC-BY |
| C4 | 364B | 800K+ | 2020 | Filtered CC (Google) | ODC-BY |
| **The Pile** (deduped) | 300B | **514K** | 2020 | Curated mix of 22 sources | MIT |
| **Dolma v1.7** | **3T** | **368K** | 2024 | OLMo's dataset (Ai2) | ODC-BY |
| CulturaX | 6.3T | 200K+ | 2023 | Multilingual (mC4 + OSCAR) | Various |
| **SmolLM-Corpus** | 230B | **379K** | 2024 | FineWeb-Edu + Cosmopedia + StarCoder | ODC-BY |

### Code Datasets

| Dataset | Size | Languages | Source |
|---------|------|-----------|--------|
| The Stack v2 | ~900B tokens | 600+ languages | GitHub (deduplicated) |
| The Stack v1 | ~300B tokens | 350+ languages | GitHub (deduplicated) |
| StarCoder Training | ~250B tokens | 86 languages | GitHub + issues |

### Specialized Datasets

| Dataset | Size | Domain |
|---------|------|--------|
| Proof-Pile 2 | ~55B tokens | Math and scientific papers |
| arXiv subset | ~28B tokens | Scientific papers |
| Wikipedia | ~4B tokens (EN) | Encyclopedia |
| PubMed | ~15B tokens | Biomedical literature |
| USPTO | ~15B tokens | Patents |
| StackExchange | ~15B tokens | Q&A |
| Cosmopedia v2 | ~39M synthetic docs | Synthetic textbooks (for SmolLM) |
| OpenWebMath | ~14B tokens | Math-focused web pages |

### Typical Data Mix for Pre-Training

Based on published recipes from LLaMA, Qwen, and others:

| Source | Typical % | Purpose |
|--------|-----------|---------|
| Web crawl (filtered) | 50-70% | General knowledge, diversity |
| Code | 10-25% | Reasoning, structured thinking |
| Books + long-form | 5-10% | Deep knowledge, coherence |
| Academic/Scientific | 5-10% | Factual accuracy |
| Wikipedia | 3-5% | Factual grounding |
| Math | 3-5% | Mathematical reasoning |
| Multilingual | 5-15% | (if building multilingual model) |
| Conversation/Q&A | 2-5% | Natural dialogue patterns |
| Synthetic (textbooks) | 5-15% | Quality uplift (Phi, SmolLM) |

---

## 21. Common SFT & Preference Datasets

### Instruction / SFT Datasets

| Dataset | Size | Quality | Notes |
|---------|------|---------|-------|
| LIMA (2023) | 1,000 | Very high | Proved "less is more" for SFT |
| Alpaca (2023) | 52K | Medium | GPT-3.5-generated, noisy |
| ShareGPT / WildChat | 70-100K | High | Real user conversations |
| OpenHermes 2.5 | 1M | Medium-High | GPT-4 + other sources |
| UltraChat | 1.5M | Medium | Synthetic multi-turn |
| SlimOrca | 518K | Medium-High | Filtered GPT-4 completions |
| Tulu 2 Mix | 326K | High | Carefully curated mix |
| Tulu 3 Mix (2024) | 940K | Very high | Best open SFT recipe |
| Magpie (2024) | 4M | Medium | Self-generated instructions |
| MetaMathQA | 395K | High | Math reasoning |
| Evol-Instruct | 70K | High | WizardLM's complexity-evolved |
| Deita (2024) | 10K | Very high | Quality+diversity selected |
| OpenMathInstruct | 1.8M | High | Math SFT (NVIDIA) |

### Preference / Alignment Datasets

| Dataset | Size | Method |
|---------|------|--------|
| Anthropic HH-RLHF | 170K pairs | Human annotators |
| UltraFeedback | 64K prompts | GPT-4 scoring |
| Nectar (2024) | 183K conversations | GPT-4 ranking |
| HelpSteer2 (NVIDIA) | 10K | Human preference ratings |
| Chatbot Arena data | 200K+ battles | Real user blind comparisons |
| Argilla DPO mix | 60K pairs | Curated from multiple sources |

---

## 22. Compute & Cost Estimates by Scale

### Rough Training Cost Estimates (2024-2025 GPU Prices)

Assumes H100 at ~$2-3/GPU-hour (cloud rental):

| Model Scale | Tokens | GPU-Hours | Estimated Cost | Hardware |
|-------------|--------|-----------|---------------|----------|
| 125M, 2.5B tokens | 2.5B | ~50-100 | ~$200 | 1x A100 for ~1 day |
| 125M, 50B tokens | 50B | ~1K-2K | ~$2K-4K | 4x A100 for ~1 week |
| 1B, 1T tokens | 1T | ~10K-20K | ~$20K-60K | 16x A100 for ~2 months |
| 7B, 1T tokens | 1T | ~50K-100K | ~$100K-300K | 64x A100/H100 for ~1 month |
| 7B, 2T tokens | 2T | ~100K-200K | ~$200K-600K | 128x H100 for ~1 month |
| 13B, 2T tokens | 2T | ~200K-400K | ~$400K-1.2M | 256x H100 for ~1 month |
| 70B, 2T tokens | 2T | ~1M-2M | ~$2M-6M | 2048x A100 for ~1 month |
| 70B, 15T tokens | 15T | ~5M-10M | ~$10M-30M | 8192x H100 for ~2 months |
| 405B, 15T tokens | 15T | ~30M | ~$60M-100M | 16384x H100 for ~2 months |
| 671B MoE, 14.8T tokens | 14.8T | ~2.8M | ~$5.6M* | 2048x H800 for ~2 months |

*DeepSeek's reported $5.6M is for the final run only, not including experiments.
Actual total cost is estimated at $500M+ including infrastructure, experiments,
and personnel.

### Post-Training Cost (Much Cheaper)

| Stage | Typical Cost for 70B | Duration |
|-------|---------------------|----------|
| SFT | $5K-50K | Hours to days |
| DPO/RLHF | $10K-100K | Days |
| RLVR/GRPO | $50K-300K | Days to weeks |
| Total post-training | <5% of pre-training cost | - |

### FLOPs Rule of Thumb

For a dense transformer:
```
Training FLOPs ~= 6 x Parameters x Tokens
```

For MoE models, use active parameters instead of total.

---

## 23. Architecture Decisions at Each Scale

### Standard Transformer Building Blocks (Modern LLMs)

| Component | 2023 Standard | 2024-2025 Standard | 2025-2026 Frontier |
|-----------|---------------|-------------------|--------------------|
| Attention | Multi-Head (MHA) | GQA / MLA / Sliding Window | MLA dominant (DeepSeek, Kimi K2.5) |
| FFN | SwiGLU | SwiGLU (unchanged) | SwiGLU (unchanged) |
| Normalization | RMSNorm (pre-norm) | RMSNorm (pre-norm, zero-centered) | RMSNorm (unchanged) |
| Position Encoding | RoPE | RoPE (NTK scaling) | None (LLaMA 4) or RoPE |
| Vocab Size | 32K | 128K+ | 128K-160K |
| Precision | bf16 | bf16 / fp8 mixed | FP8 microscaling, FP4 (Blackwell) |
| Parallelism | FSDP / TP | FSDP + TP + PP + EP (3D+) | PD disaggregation + DEP |
| Model Type | Dense | Dense or MoE | MoE dominant at frontier |
| Context | 4K-8K | 8K-128K | 128K-10M |

### Architecture by Model Size

| Scale | Layers | Hidden Dim | Heads | Context | Notes |
|-------|--------|-----------|-------|---------|-------|
| 125M | 12 | 768 | 12 | 1K-2K | GPT-2 small |
| 350M | 24 | 1024 | 16 | 1K-2K | GPT-2 medium |
| 1.5B | 48 | 1600 | 25 | 1K-2K | GPT-2 XL |
| 7B | 32 | 4096 | 32 | 4K-8K | LLaMA standard |
| 13B | 40 | 5120 | 40 | 4K-8K | LLaMA standard |
| 34B | 48 | 8192 | 64 | 4K-8K | Code Llama |
| 70B | 80 | 8192 | 64 (8 KV) | 8K | GQA (8 KV heads) |
| 405B | 126 | 16384 | 128 (8 KV) | 8K (ext 128K) | GQA (8 KV heads) |

### Attention Evolution

| Type | Description | KV Cache Size | Used By |
|------|------------|---------------|---------|
| **MHA** | Every head has its own KV | Full (n_heads x head_dim) | GPT-2, GPT-3 |
| **MQA** | All heads share 1 KV pair | 1/n_heads of MHA | PaLM, Falcon |
| **GQA** | Groups of heads share KV | n_kv_heads x head_dim | LLaMA 2/3, Mistral |
| **MLA** | Compress KV into low-rank latent | Latent dim (much smaller) | DeepSeek-V2/V3 |
| **Sliding Window** | Attend to last W tokens only | W x head_dim (fixed) | Mistral, Gemma 2 |

### MoE (Mixture of Experts) Trend

By 2025-2026, **every frontier model** is MoE. Dense models remain only for
small/medium scale (<32B) or for specific deployment constraints.

| Model | Total Params | Active Params | Experts | Active Experts |
|-------|-------------|---------------|---------|----------------|
| Mixtral 8x7B | ~47B | ~13B | 8 | 2 |
| Mixtral 8x22B | ~141B | ~39B | 8 | 2 |
| DeepSeek-V3/V3.2 | 671-685B | 37B | 256 | 8 |
| Qwen3-235B | 235B | 22B | 128 | 8 |
| LLaMA 4 Scout | 109B | 17B | 16 | 1+shared |
| LLaMA 4 Maverick | 400B | 17B | 128 | 1+shared |
| LLaMA 4 Behemoth | ~2T | 288B | 16-128 | TBD |
| Kimi K2/K2.5 | 1T | 32B | 384 | 8+shared |
| gpt-oss-120B | 117B | 5.1B | MoE | small subset |

**MoE advantage**: Same quality as a dense model with 3-10x fewer active
parameters = cheaper inference.

**2025-2026 architecture innovations:**
- **MLA (Multi-Latent Attention)**: Now used by DeepSeek, Kimi K2/K2.5, and
  others. Compresses KV cache via low-rank latents for massive memory savings.
- **DeepSeek Sparse Attention (DSA)**: Introduced Dec 2025 in V3.2-Exp. Reduces
  attention cost for long sequences by attending to a sparse subset of positions.
- **mHC (Manifold-Constrained Hyper-Connections)**: Dec 2025, DeepSeek's new
  residual path architecture. Replaces standard skip connections with
  manifold-constrained pathways for better gradient flow.
- **No Positional Embeddings**: LLaMA 4 removes traditional positional encoding
  entirely, using temperature scaling instead for long-context generalization.

---

## 24. The Typical Development Lifecycle

Here's the realistic timeline for building an LLM from scratch:

### Phase 1: Preparation (2-6 months)
- [ ] Decide target scale (e.g., 1B, 7B, 70B)
- [ ] Build/acquire data pipeline (collection, filtering, dedup)
- [ ] Train tokenizer on your corpus
- [ ] Set up training infrastructure (distributed training, monitoring)
- [ ] Implement model architecture
- [ ] Run unit tests and small-scale validation

### Phase 2: Scaling Law Experiments (1-3 months)
- [ ] Train hundreds of models at 10M-100M scale
- [ ] Sweep: learning rate, batch size, data mix ratios, architecture choices
- [ ] Fit scaling laws to predict performance at target scale
- [ ] Select final architecture and hyperparameters

### Phase 3: Validation Runs (2-4 weeks)
- [ ] Train 2-5 models at 1B-3B scale with top candidates
- [ ] Validate scaling law predictions hold
- [ ] Finalize data mix

### Phase 4: Pre-Training (1-3 months)
- [ ] Launch the big run at target scale
- [ ] Monitor loss curves, gradient norms, activation statistics
- [ ] Handle failures (hardware crashes, loss spikes, NaN)
- [ ] Collect intermediate checkpoints

### Phase 5: Mid-Training (1-2 weeks)
- [ ] Long-context extension training
- [ ] Domain-specific data enrichment
- [ ] Quality-focused cooldown phase

### Phase 6: Post-Training (2-6 weeks)
- [ ] Supervised Fine-Tuning on curated instruction data
- [ ] Preference alignment (DPO or RLHF)
- [ ] Safety alignment (red-teaming, refusal training)
- [ ] Reasoning training (GRPO if applicable)

### Phase 7: Evaluation & Release (1-2 weeks)
- [ ] Run comprehensive benchmark suite (lm-eval-harness)
- [ ] Human evaluation / Chatbot Arena submission
- [ ] Safety evaluation (ALERT, HarmBench, XSTest)
- [ ] Write model card / technical report
- [ ] Quantize for deployment (AWQ/GPTQ/GGUF)
- [ ] Set up serving infrastructure (vLLM/SGLang)
- [ ] Release weights / API

---

## 25. Evolution of Transformer Components (2017-2026)

This section traces the evolution of every major building block in the Transformer
architecture, from the original 2017 design to the converged 2025-2026 standard.
Statistics below draw on a 53-model survey ("The Crystallization of Transformer
Architectures", jytan.io, 2025) covering every major open- and closed-weight LLM
from GPT-1 (2018) through Trinity (Dec 2025).

---

### 25.1 Attention Mechanisms

The attention mechanism is the core of every Transformer. Its evolution has been
driven by a single goal: **reduce KV cache memory** without sacrificing quality.

| Year | Mechanism | Key Idea | KV Cache per Token | Introduced By |
|------|-----------|----------|-------------------|---------------|
| 2017 | **MHA** (Multi-Head Attention) | Each head has independent Q, K, V projections | `n_heads x d_head` (full) | Vaswani et al. ("Attention Is All You Need") |
| 2019 | **MQA** (Multi-Query Attention) | All heads share a single K, V pair | `1 x d_head` (1/n_heads of MHA) | Shazeer ("Fast Transformer Decoding") |
| 2023 | **GQA** (Grouped-Query Attention) | Heads are grouped; each group shares one K, V pair | `n_kv_groups x d_head` | Ainslie et al. (LLaMA 2) |
| 2024 | **MLA** (Multi-Latent Attention) | Compress K, V into a low-rank latent vector | `d_latent` (much smaller) | DeepSeek-V2 |
| 2025 | **DSA** (DeepSeek Sparse Attention) | Attend to sparse subset of positions | Context-dependent | DeepSeek-V3.2-Exp |

**How it works -- MHA vs GQA vs MLA:**

```
MHA (2017):  Q [n_heads, d_head]  x  K [n_heads, d_head]  ->  full KV cache
             Every head does its own thing. Maximum expressiveness, maximum memory.

MQA (2019):  Q [n_heads, d_head]  x  K [1, d_head]  ->  1/n_heads KV cache
             All heads share ONE key-value pair. Extreme memory savings, quality drop.

GQA (2023):  Q [n_heads, d_head]  x  K [n_kv_groups, d_head]  ->  intermediate KV cache
             Tunable: n_kv_groups=1 is MQA, n_kv_groups=n_heads is MHA.
             LLaMA 2 70B: 64 Q heads, 8 KV groups (8x reduction).

MLA (2024):  Compress KV into latent c_kv = W_dkv @ x  (d_latent << n_heads*d_head)
             Reconstruct K, V on-the-fly from latent during attention.
             Cache only the latent vector, not full KV.
             DeepSeek-V2/V3: 93.3% KV cache reduction vs MHA.
```

**Adoption across 53 models (2018-2025):**
- MHA: 27 of 53 (51%) -- the original default, used by GPT family, OPT, BLOOM, Falcon
- GQA: 23 of 53 (43%) -- dominant post-LLaMA 2 (2023), used by LLaMA 2/3/4, Mistral, Qwen, Gemma
- MLA: 3 of 53 (6%) -- DeepSeek-V2, DeepSeek-V3/R1, Kimi K2/K2.5

**Other attention innovations:**
- **Sliding Window Attention** (Longformer 2020, revived by Mistral 2023): Each token
  attends only to the last W tokens. Gives O(W) KV cache instead of O(T). Gemma 3
  uses a 5:1 local-to-global ratio with W=1024.
- **FlashAttention** (Dao 2022): IO-aware exact attention algorithm. Does not change
  the math, but reorganizes memory access for 2-4x wall-clock speedup. FlashAttention-2
  (2023) added better GPU parallelism. FlashAttention-3 (2024) added FP8 and pipelining.
- **QK-Norm** (2024-2025): Apply RMSNorm to Q and K vectors before computing attention
  scores. Prevents attention logit growth in deep models. Used by Gemma 3, Qwen3,
  GLM-4.5, Kimi K2, Trinity.
- **Lightning Attention** (MiniMax, 2025): Linear-complexity attention variant for
  ultra-long contexts.

**The trajectory:** MHA (max quality) -> MQA (min cache) -> GQA (balanced) -> MLA
(better quality than MHA + smaller cache than GQA). By 2026, new frontier models
choose either GQA (safe choice) or MLA (aggressive optimization).

---

### 25.2 Feed-Forward Networks & Activation Functions

The FFN block consumes ~2/3 of a Transformer's parameters. Its evolution centers on
**activation function choice** and **gating mechanisms**.

| Year | Activation / FFN Type | Formula | Used By |
|------|----------------------|---------|---------|
| 2017 | **ReLU FFN** | `max(0, xW1 + b1)W2 + b2` | Original Transformer, T5, OPT |
| 2018 | **GELU FFN** | `x * Phi(x)` (Gaussian CDF gate) | GPT-2, GPT-3, BERT, Gopher, BLOOM |
| 2020 | **SwiGLU** (paper) | `(Swish(xW1) * xV)W2` (3 weight matrices) | Shazeer "GLU Variants Improve Transformer" |
| 2022 | **GeGLU** | `(GELU(xW1) * xV)W2` | Gemma family |
| 2023 | **SwiGLU** (adopted) | Same as above | LLaMA (first major adopter), became standard |

**Why SwiGLU won:**
- The gate (`Swish(xW1)`) is **data-dependent**: it dynamically decides which features
  pass through, unlike ReLU which is a fixed threshold.
- Despite requiring 3 weight matrices instead of 2, the hidden dimension is reduced
  from 4x to 8/3x (~2.67x) so total parameter count stays similar.
- ReLU suffers from **dead neurons** (permanently zero outputs), GELU is smoother but
  still non-gated. SwiGLU combines smooth gating with multiplicative interaction.

**Adoption across 53 models:**
- ReLU: 5 of 53 (9.4%) -- only early models (GPT-1, T5, OPT)
- GELU: 10 of 53 (18.9%) -- GPT-2/3, BLOOM, Gopher
- **SwiGLU: 33 of 53 (62.3%)** -- universal after LLaMA (2023)
- GeGLU: 5 of 53 (9.4%) -- Gemma family
- Combined gated (SwiGLU + GeGLU): **38 of 53 (71.7%)**

**FFN dimension ratio evolution:**
```
2017-2022:  d_ff = 4 * d_model   (2 weight matrices: W1 [d,4d], W2 [4d,d])
2023-2026:  d_ff = 8/3 * d_model  (3 weight matrices: W1 [d,8d/3], V [d,8d/3], W2 [8d/3,d])
            Typically rounded: LLaMA 7B uses 11008 for d_model=4096 (2.686x)
```

**MoE replaces the FFN:** In Mixture-of-Experts models, each "expert" is a
separate SwiGLU FFN. A router selects which experts activate per token. This is
covered in Section 10.

---

### 25.3 Normalization

Normalization prevents activations from exploding or vanishing during training.
Its evolution moved from post-norm to pre-norm, then from LayerNorm to RMSNorm.

| Year | Technique | Where Applied | Key Change | Used By |
|------|-----------|---------------|-----------|---------|
| 2017 | **Post-LayerNorm** | After attention + FFN | Original Transformer design | Transformer, GPT-1 only |
| 2019 | **Pre-LayerNorm** | Before attention + FFN | Much better training stability | GPT-2 (introduced), GPT-3, OPT, BLOOM |
| 2019 | **RMSNorm** (paper) | Same as pre-LN | Removes mean-centering, keeps only variance scaling | Zhang & Sennrich |
| 2023 | **Pre-RMSNorm** (adopted) | Before attention + FFN | Faster than LayerNorm (~20%), same quality | LLaMA (first major adopter) |
| 2024 | **QK-Norm** | Inside attention (on Q, K) | Stabilizes attention logits in deep models | Gemma 3, Qwen3, GLM-4.5, Kimi K2 |
| 2024 | **DeepNorm** | Residual path scaling | Special init for very deep (~1000L) models | MiniMax M2 |
| 2025 | **Zero-centered RMSNorm** | Same as RMSNorm | Adds learned offset: `x * (1 + gamma) / RMS(x)` | Gemma 2/3 |
| 2025 | **Pre + Post RMSNorm** | Before AND after sublayers | Extra stability for local attention | Gemma 3 |
| 2025 | **Depth-scaled RMSNorm** | Scales with `1/sqrt(L)` | Prevents gradient explosion in deep nets | Trinity |

**LayerNorm vs RMSNorm:**
```
LayerNorm:  y = (x - mean(x)) / sqrt(var(x) + eps) * gamma + beta
            2 learned params (gamma, beta), 2 reductions (mean, var)

RMSNorm:    y = x / sqrt(mean(x^2) + eps) * gamma
            1 learned param (gamma), 1 reduction (RMS)
            ~20% faster, same training stability, no quality loss
```

**Adoption across 53 models:**
- Post-norm: 2 of 53 (3.8%) -- only Transformer (2017) and GPT-1 (2018)
- Pre-LayerNorm: 10 of 53 (18.9%) -- GPT-2, GPT-3, OPT, BLOOM, Command A
- **Pre-RMSNorm: 41 of 53 (77.4%)** -- universal after LLaMA (2023)

**The trajectory:** Post-norm (unstable for deep models) -> Pre-norm (stable, but
LayerNorm computes unnecessary mean) -> RMSNorm (drop the mean, keep the variance
-- simpler, faster, same quality). Now essentially ubiquitous.

---

### 25.4 Positional Encoding

Transformers have no inherent notion of token order. Positional encoding adds
sequence position information. The evolution moved from absolute to relative to
rotary embeddings.

| Year | Method | Type | Max Length | Key Property | Used By |
|------|--------|------|-----------|--------------|---------|
| 2017 | **Sinusoidal** | Absolute, fixed | Theoretically unbounded | No learned params, handcrafted | Original Transformer only |
| 2018 | **Learned Absolute** | Absolute, learned | Training length | Simple embedding lookup | GPT-1, GPT-2, GPT-3, OPT |
| 2019 | **Relative (T5-style)** | Relative, learned bias | Unbounded | Bucket-based relative distances | T5, LaMDA, Gopher |
| 2021 | **RoPE** (paper) | Relative, rotation | Theoretically unbounded | Rotary matrix applied to Q, K | Su et al. |
| 2022 | **ALiBi** | Relative, linear bias | Unbounded | Linear penalty on distance, no learned params | BLOOM |
| 2023 | **RoPE** (adopted) | Same | Training length (extendable) | Elegant math, easy to extend | LLaMA (first major adopter) |

**How RoPE works (simplified):**
```
Instead of adding position info to the embeddings,
RoPE ROTATES the query and key vectors by an angle proportional to their position:

  q_rotated = RoPE(q, pos_q)    k_rotated = RoPE(k, pos_k)
  attention_score = q_rotated . k_rotated

The rotation angle depends on the DIFFERENCE (pos_q - pos_k),
making it naturally capture relative position.
Bonus: it works in the complex plane, so pairs of dimensions rotate together.
```

**RoPE extension methods (for context length beyond training):**

| Year | Method | Idea | Result |
|------|--------|------|--------|
| 2023 | **Position Interpolation (PI)** | Scale positions to fit within training range | 2-4x extension with fine-tuning |
| 2023 | **NTK-Aware Scaling** | Scale the frequency base instead of positions | Better long-range preservation |
| 2023 | **YaRN** | Combine NTK scaling + attention temperature | 8-128x extension |
| 2024 | **LongRoPE** | Per-dimension scaling factors, progressive extension | 2M+ context windows |
| 2025 | **iRoPE** (LLaMA 4) | Interleave RoPE layers with no-position layers | 10M context (Scout) |

**The hybrid RoPE+NoPE trend (2025):**
- LLaMA 4 uses **iRoPE**: alternating layers of RoPE and NoPE (no positional 
  encoding). NoPE layers capture content similarity regardless of distance.
- Command A (Cohere, 2025): Explicit RoPE+NoPE hybrid.
- Trinity (Dec 2025): RoPE+NoPE with depth-scaled normalization.
- Rationale: mixing "where" information (RoPE) with "what" information (NoPE)
  lets the model independently match on content vs. position.

**Adoption across 53 models:**
- Sinusoidal: 1 of 53 (1.9%) -- original Transformer only
- Learned Absolute: 6 of 53 (11.3%) -- GPT-1/2/3, OPT
- Relative (T5/ALiBi): 5 of 53 (9.4%) -- T5, BLOOM, LaMDA, Gopher
- **RoPE: 37 of 53 (69.8%)** -- dominant since LLaMA (2023)
- RoPE+NoPE hybrid: 4 of 53 (7.5%) -- LLaMA 4, Command A, Trinity

---

### 25.5 Optimizers

The optimizer determines how gradient updates modify weights. Adam/AdamW has
dominated for a decade; Muon is the first serious challenger.

| Year | Optimizer | Key Innovation | Memory Overhead | Used By |
|------|-----------|---------------|-----------------|---------|
| 2014 | **Adam** | Adaptive per-parameter learning rates + momentum | 2x model size (m, v states) | Original standard |
| 2017 | **AdamW** | Decoupled weight decay (fixes Adam's L2 bug) | 2x model size | GPT-2, GPT-3, LLaMA, most LLMs |
| 2018 | **Adafactor** | Factored second moments, lower memory | ~1.3x model size | T5, PaLM |
| 2019 | **LAMB** | Layer-wise adaptive scaling for large batches | 2x model size | BERT large-batch training |
| 2023 | **Lion** | Evolutionary-discovered, sign-based updates | 1x model size (m only) | Google research |
| 2023 | **Sophia** | Second-order info via diagonal Hessian estimate | 2x model size + Hessian | Stanford research |
| 2024 | **Muon** | Matrix-aware Newton-Schulz orthogonalization | 1.33x model size | Keller Jordan (NanoGPT) |
| 2025 | **MuonClip** | Muon + gradient clipping for MoE stability | 1.33x model size | Kimi K2 |

**Why AdamW has been king:**
```
AdamW maintains two running averages per parameter:
  m = beta1 * m + (1 - beta1) * grad           (momentum, typically beta1=0.9)
  v = beta2 * v + (1 - beta2) * grad^2          (variance, typically beta2=0.95)
  param -= lr * (m / sqrt(v + eps) + wd * param)   (decoupled weight decay)

Simple, robust, well-understood. Nearly every LLM from GPT-2 to LLaMA 3 uses it.
```

**Why Muon matters (2024-2025):**
- Uses Newton-Schulz orthogonalization: approximately whitens the gradient matrix
  before applying updates. This is a form of second-order optimization.
- **~2x faster convergence** than AdamW in published experiments.
- **33% less optimizer memory** (no per-parameter variance estimate).
- Moonlight 16B (Muon-trained, 2025) matches Llama 3.1 8B quality.
- Adopted by: Kimi K2, GLM-4.5, INTELLECT-3, Trinity.
- Becoming the default for cost-conscious frontier labs.

**Learning rate schedules:**

| Schedule | Shape | Used By | Notes |
|----------|-------|---------|-------|
| **Linear warmup + cosine decay** | Ramp up, then smooth decrease to ~10% of peak | GPT-3, LLaMA, most models | The standard for 5+ years |
| **WSD (Warmup-Stable-Decay)** | Warmup -> flat -> rapid decay | DeepSeek-V3, MiniCPM | Allows anytime checkpointing during stable phase |
| **Trapezoidal** | Warmup -> flat -> linear decay | Some open-source projects | Simpler alternative to cosine |
| **CoolDown** | Any schedule + final low-LR phase on high-quality data | LLaMA 3, Qwen2.5 | Quality improvement at end of training |

---

### 25.6 Tokenizers & Vocabulary Size

The tokenizer determines how raw text becomes integer token IDs. The evolution has
been from word-level to subword, with steadily growing vocabulary sizes.

**Tokenization algorithms:**

| Year | Algorithm | Key Idea | Used By |
|------|-----------|----------|---------|
| 2016 | **BPE** (Byte Pair Encoding) | Iteratively merge most frequent character pairs | GPT-2, GPT-3, RoBERTa, most LLMs |
| 2018 | **SentencePiece** | Language-agnostic (treats input as raw byte stream, no pre-tokenization) | T5, LLaMA, Gemma, multilingual models |
| 2018 | **WordPiece** | Probabilistic merge scoring (max likelihood, not frequency) | BERT, DistilBERT |
| 2018 | **Unigram LM** | Start large, prune to target size (better morphology) | Often used inside SentencePiece |
| 2022 | **tiktoken** | BPE with efficient Rust implementation + byte-level fallback | GPT-3.5, GPT-4, GPT-5 (OpenAI) |
| 2024 | **BPE + byte-fallback** | SentencePiece BPE with byte-level fallback for unknown chars | LLaMA 3, Qwen2.5, DeepSeek-V3 |

**BPE is the winner:** Used by the vast majority of modern LLMs. SentencePiece is
just a framework that can implement BPE (or Unigram); most "SentencePiece" models
actually use BPE internally. BPE has 25-29% higher compression ratio than Unigram.

**Vocabulary size evolution:**

| Era | Typical Vocab Size | Models | Why |
|-----|-------------------|--------|-----|
| 2018-2019 | 30K-50K | GPT-2 (50,257), BERT (30,522) | English-focused, small models |
| 2020-2022 | 50K-65K | GPT-3 (50,257), BLOOM (250K multilingual) | Conservative, English-dominant |
| 2023 | 32K-100K | LLaMA 1 (32,000), Mistral (32,000) | SentencePiece BPE, still conservative |
| 2024 | 128K-152K | LLaMA 3 (128,256), Qwen2 (151,643), DeepSeek-V3 (128,000) | Multilingual + code coverage |
| 2025 | 128K-262K | Qwen3 (152K), Gemma 3 (262K), LLaMA 4 (202K), Command A (255K) | Broader script coverage |

**Why vocabulary sizes are growing:**
1. **Multilingual coverage**: A 32K vocabulary over-fragments non-Latin scripts
   (Chinese, Hindi, Arabic) into many byte-level tokens. 128K+ vocab covers more
   languages with fewer tokens per word, improving efficiency and fairness.
2. **Code coverage**: Programming languages have many unique identifiers. Larger
   vocabs can represent common code patterns as single tokens.
3. **Compression efficiency**: Larger vocab = fewer tokens per document = more text
   fits in the same context window. Qwen2's 152K vocab vs LLaMA 1's 32K means ~2x
   more text per context length for some languages.
4. **Embedding size trade-off**: Larger vocab means a larger embedding table, but
   the cost is modest compared to the transformer body at scale.

---

### 25.7 Training Precision

The numerical precision used during training has evolved to reduce memory and
increase throughput.

| Year | Precision | Bits | Memory per Param | Used By |
|------|-----------|------|-----------------|---------|
| 2017-2019 | **FP32** | 32 | 4 bytes | Original Transformer, GPT-1 |
| 2019-2022 | **FP16 + loss scaling** | 16 | 2 bytes | GPT-2, GPT-3 (mixed precision) |
| 2022-2024 | **BF16** (Brain Float 16) | 16 | 2 bytes | LLaMA, Mistral, most modern models |
| 2024-2025 | **FP8 (E4M3/E5M2)** | 8 | 1 byte | DeepSeek-V3 (FP8 training), LLaMA 4 |
| 2025-2026 | **FP4 (microscaling)** | 4 | 0.5 bytes | Blackwell GPU (native FP4 support) |

**Why BF16 replaced FP16:**
```
FP16: 1 sign + 5 exponent + 10 mantissa  ->  range [-65504, 65504]
BF16: 1 sign + 8 exponent + 7 mantissa   ->  range [-3.4e38, 3.4e38]

BF16 has SAME exponent range as FP32 (no overflow risk) but less precision.
FP16 has more precision but MUCH smaller range (frequent overflow/underflow).
BF16 "just works" without loss scaling tricks. FP16 requires careful management.
```

**FP8 training (2024-2025):**
- DeepSeek-V3 trains entirely in FP8 (E4M3 for forward, E5M2 for gradients).
- LLaMA 4 uses FP8 training with MetaP initialization.
- Halves memory and doubles throughput vs BF16 with careful scaling.
- Requires per-tensor or per-channel scaling factors to maintain quality.

---

### 25.8 Block Structure (Serial vs Parallel)

How the attention and FFN sublayers are arranged within each Transformer block:

| Structure | How It Works | Adoption | Used By |
|-----------|-------------|----------|---------|
| **Serial** (sequential) | `x = x + Attn(Norm(x))` then `x = x + FFN(Norm(x))` | 48 of 53 (91%) | LLaMA, Mistral, DeepSeek, Qwen, Gemma |
| **Parallel** | `x = x + Attn(Norm(x)) + FFN(Norm(x))` (computed simultaneously) | 5 of 53 (9%) | GPT-J, GPT-NeoX, PaLM, Falcon 2, Command A |

Serial is the overwhelmingly dominant choice. Parallel saves one sequential step
but is slightly less expressive. PaLM found parallel gave ~15% throughput gain
at >8B scale with minimal quality loss, but most labs chose serial for simplicity.

---

### 25.9 Architecture Convergence: The 2025 Standard LLM Recipe

Analysis of 53 models from 2018-2025 reveals a striking convergence. By 2025,
the "default" LLM recipe has crystallized:

```
THE 2025 STANDARD LLM RECIPE
=============================
Normalization:     Pre-RMSNorm                (77.4% of all models, ~100% post-2023)
Activation:        SwiGLU                     (62.3% overall, ~90% post-2023)
Position:          RoPE                       (69.8% overall, ~95% post-2023)
Attention:         GQA or MLA                 (49% combined, nearly all post-2023)
Block structure:   Serial (Attn -> FFN)       (91% of all models)
Vocab size:        128K-200K                  (all 2024-2025 frontier models)
Precision:         BF16 or FP8                (BF16 universal, FP8 frontier)
Optimizer:         AdamW (or Muon for 2025+)  
LR schedule:       Cosine decay (or WSD)
MoE:               Yes (60% of 2025 models)   
Context:           128K+ base, 1M+ extended
```

**How each component "won" (year of convergence):**
- Pre-norm (2019, GPT-2) -- immediate adoption
- BPE tokenization (2018) -- never seriously challenged
- RoPE (2023, LLaMA) -- displaced learned absolute and ALiBi within one year
- RMSNorm (2023, LLaMA) -- displaced LayerNorm within one year
- SwiGLU (2023, LLaMA) -- displaced GELU/ReLU within one year
- GQA (2023, LLaMA 2) -- displaced MHA for large models within one year
- BF16 (2022-2023) -- displaced FP16 mixed precision
- The **LLaMA effect**: LLaMA (Feb 2023) single-handedly popularized RoPE + RMSNorm
  + SwiGLU + Pre-norm. Nearly every model released after LLaMA adopted this exact
  combination. LLaMA didn't invent any of these -- it combined them first at scale.

**2025-2026 frontier models (all following the recipe + extensions):**

| Model | Date | Norm | Position | FFN | Attention | MoE | Vocab | Notable |
|-------|------|------|----------|-----|-----------|-----|-------|---------|
| DeepSeek-V3 | 2024-12 | Pre RMSNorm | RoPE | SwiGLU | MLA | 256E/8act | 128K | Aux-free; FP8 |
| DeepSeek R1 | 2025-01 | Pre RMSNorm | RoPE | SwiGLU | MLA | 256E+1/8act | 128K | GRPO reasoning |
| Gemma 3 | 2025-03 | Pre+Post RMSNorm | RoPE | GeGLU | GQA | No | 262K | QK-norm; 5:1 local/global |
| LLaMA 4 Scout | 2025-04 | Pre RMSNorm | iRoPE | SwiGLU | GQA | 16E+1/var | 202K | MetaP init; FP8; 10M ctx |
| LLaMA 4 Maverick | 2025-04 | Pre RMSNorm | iRoPE | SwiGLU | GQA | 128E+1/var | 202K | MetaP init; FP8 |
| Qwen3 | 2025-05 | Pre RMSNorm | RoPE | SwiGLU | GQA | No (dense) | 152K | QK-Norm |
| Qwen3-235B | 2025-05 | Pre RMSNorm | RoPE | SwiGLU | GQA | 128E/8act | 152K | Thinking/Non-Thinking |
| GLM-4.5 | 2025-07 | Pre RMSNorm | RoPE | SwiGLU | GQA | 64E/4act | 150K | QK-Norm; Muon |
| Kimi K2 | 2025-07 | Pre RMSNorm | RoPE | SwiGLU | MLA | 384E/8act | 130K | MuonClip |
| INTELLECT-3 | 2025-11 | Pre RMSNorm | RoPE | SwiGLU | GQA | 64E/4act | 150K | Decentralized training |
| Trinity | 2025-12 | Depth-scaled RMSNorm | RoPE+NoPE | SwiGLU+Gated | GQA | 128E/8act | 32K | Sigmoid routing |

**What remains un-converged (areas of active research in 2025-2026):**
1. **Attention variant**: GQA vs MLA (MLA is technically superior but harder to implement)
2. **Positional encoding**: Pure RoPE vs hybrid RoPE+NoPE (iRoPE gaining traction)
3. **Optimizer**: AdamW vs Muon (Muon adopted by 3+ frontier labs, but AdamW still standard)
4. **MoE routing**: Top-K vs sigmoid gating vs auxiliary-loss-free (DeepSeek) vs no auxiliary (LLaMA 4)
5. **Expert count**: 16 (LLaMA 4 Scout) vs 128 (Maverick) vs 256 (DeepSeek) vs 384 (Kimi K2)
6. **Context encoding**: RoPE everywhere vs iRoPE interleaving vs sliding window ratios

---

### 25.10 Timeline: When Each Component Was Adopted

```
2017  |  Transformer: MHA + ReLU FFN + Post-LayerNorm + Sinusoidal PE + FP32
      |
2018  |  GPT-1: Learned absolute PE + Pre-LayerNorm (decoder-only)
      |  BERT: WordPiece tokenizer + MLM (encoder-only)
      |  SentencePiece: Language-agnostic tokenization framework
      |
2019  |  GPT-2: BPE tokenizer (50K vocab) + Pre-LayerNorm standard
      |  RMSNorm paper (Zhang & Sennrich) -- not yet adopted
      |  T5: Relative position bias
      |
2020  |  GPT-3: Scaled up GPT-2 recipe (175B, same architecture)
      |  SwiGLU paper (Shazeer) -- not yet adopted
      |  Longformer: Sliding window attention
      |
2021  |  RoPE paper (Su et al.) -- not yet adopted
      |  PaLM: Parallel attention + FFN block
      |
2022  |  BLOOM: ALiBi positional encoding (linear bias)
      |  FlashAttention: IO-aware exact attention (2-4x speedup)
      |  BF16 begins replacing FP16 for training
      |  Chinchilla: Optimal scaling law (20 tokens/param)
      |
2023  |  *** THE LLAMA REVOLUTION ***
      |  LLaMA (Feb): RoPE + RMSNorm + SwiGLU + Pre-norm (all adopted from papers)
      |  LLaMA 2 (Jul): + GQA (Grouped-Query Attention)
      |  Mistral 7B (Sep): + Sliding Window Attention
      |  Every subsequent model copies this recipe.
      |  tiktoken (OpenAI): Fast BPE implementation
      |
2024  |  DeepSeek-V2 (May): MLA (Multi-Latent Attention)
      |  LLaMA 3 (Apr): 128K vocab, 128K context, massive over-training
      |  FlashAttention-2: Better GPU parallelism
      |  FP8 training begins (DeepSeek-V3)
      |  Muon optimizer (Keller Jordan, NanoGPT speedrun)
      |
2025  |  DeepSeek-V3 (Jan): MLA + FP8 + 256 experts + aux-free routing
      |  LLaMA 4 (Apr): iRoPE (interleaved RoPE+NoPE) + 10M context
      |  Kimi K2 (Jul): MLA + MuonClip + 384 experts
      |  GLM-4.5 (Jul): Muon optimizer adopted at scale
      |  QK-Norm: Appears in Gemma 3, Qwen3, GLM-4.5, Kimi K2
      |  Trinity (Dec): RoPE+NoPE + depth-scaled norm + sigmoid routing
      |
2026  |  FP4 microscaling (Blackwell native)
      |  >1M context standard for frontier models
      |  MoE standard for all frontier-scale models
```

---

## 26. Key References & Papers

### Foundational Papers

| Paper | Year | Key Contribution |
|-------|------|-----------------|
| Attention Is All You Need | 2017 | The Transformer architecture |
| GPT-2: Language Models are Unsupervised Multitask Learners | 2019 | Scaling up language models |
| Scaling Laws for Neural Language Models (Kaplan et al.) | 2020 | First scaling laws |
| Training Compute-Optimal Language Models (Chinchilla) | 2022 | Optimal token/param ratio |
| LLaMA: Open and Efficient Foundation Language Models | 2023 | Over-training small models |
| LLaMA 2: Open Foundation and Fine-Tuned Chat Models | 2023 | Open RLHF pipeline |
| The Llama 3 Herd of Models | 2024 | Massive over-training at scale |

### Data & Pre-Training

| Paper | Year | Key Contribution |
|-------|------|-----------------|
| The Pile: An 800GB Dataset | 2020 | Standard open pre-training dataset |
| FineWeb: 15T Tokens of Web Data | 2024 | State-of-the-art web filtering |
| DataComp-LM (DCLM) | 2024 | Data-centric LLM competition |
| Dolma: Open Corpus for Language Models | 2024 | Ai2's reproducible dataset |
| Textbooks Are All You Need (Phi) | 2023 | Quality over quantity |
| SlimPajama: A 627B Token Dataset | 2023 | Deduplicated RedPajama |
| Ultra-FineWeb | 2025 | LLM-annotated web quality at scale |
| BaichuanSEED | 2024 | Systematic data pipeline documentation |

### Alignment & Post-Training

| Paper | Year | Key Contribution |
|-------|------|-----------------|
| InstructGPT / RLHF | 2022 | RLHF pipeline for alignment |
| DPO: Direct Preference Optimization | 2023 | Simpler alternative to RLHF |
| LIMA: Less Is More for Alignment | 2023 | 1K SFT examples suffice |
| Tulu 2/3 | 2023/2024 | Best open post-training recipe |
| DeepSeek R1 | 2025 | RLVR + GRPO for reasoning |
| DAPO / Dr. GRPO | 2025 | GRPO improvements |
| TR-DPO | 2024 | Trust-region DPO (~19% improvement) |
| Multi-Objective GRPO | 2024 | Multiple reward objectives simultaneously |
| PPO vs DPO Study | 2024 | PPO outperforms DPO in head-to-head |

### Architecture Innovations

| Paper | Year | Key Contribution |
|-------|------|-----------------|
| GQA: Grouped-Query Attention | 2023 | Efficient attention |
| DeepSeek-V2 (MLA) | 2024 | Multi-Latent Attention |
| DeepSeek-V3 | 2024 | Auxiliary-loss-free MoE + MLA + sigmoid gating |
| Gated DeltaNet | 2025 | Subquadratic attention alternative |
| Switch Transformers | 2021 | Sparse expert routing at scale |
| LocMoE | 2024 | Locality-aware expert routing |
| DeepSpeed-TED | 2024 | Hybrid expert-data parallelism |
| Fast Transformer Decoding (MQA) | 2019 | Multi-Query Attention |
| GLU Variants Improve Transformer (SwiGLU) | 2020 | Gated linear units with Swish activation |
| RoFormer / RoPE (Su et al.) | 2021 | Rotary positional embeddings |
| RMSNorm (Zhang & Sennrich) | 2019 | Simpler normalization without mean centering |
| FlashAttention (Dao) | 2022 | IO-aware exact attention (2-4x speedup) |
| FlashAttention-2 | 2023 | Improved parallelism for FlashAttention |
| Muon Optimizer (Keller Jordan) | 2024 | Matrix-aware Newton-Schulz optimizer |
| YaRN: Efficient Context Window Extension | 2023 | NTK + temperature scaling for context |
| The Crystallization of Transformer Architectures | 2025 | 53-model survey of component adoption |

### Training Stability & Infrastructure

| Paper | Year | Key Contribution |
|-------|------|-----------------|
| SPAM Optimizer | 2024 | Spike-aware Adam with momentum reset |
| ZClip | 2024 | Z-score-based adaptive gradient clipping |
| Spike No More | 2024 | Explains loss spikes via exploding gradients |
| L4 Failure Study | 2024 | 428 LLM training failures analyzed |
| Give Me BF16 or Give Me Death | 2024 | FP8 vs BF16 vs W4A16-INT analysis |
| ZeRO: Memory Optimization for Trillion-Param Models | 2019 | Foundation for DeepSpeed |

### Quantization & Serving

| Paper | Year | Key Contribution |
|-------|------|-----------------|
| GPTQ | 2022 | Post-training quantization via Hessian |
| AWQ | 2023 | Activation-aware weight quantization |
| vLLM / PagedAttention | 2023 | Paged KV cache for efficient serving |
| SGLang | 2024 | Radix attention for prefix caching |

### Evaluation

| Paper | Year | Key Contribution |
|-------|------|-----------------|
| lm-evaluation-harness | 2023 | Standard evaluation framework (60+ benchmarks) |
| Chatbot Arena | 2024 | Human blind comparison Elo ranking |
| MMLU / MMLU-Pro | 2020/2024 | Knowledge evaluation at scale |
| Open LLM Leaderboard v2 | 2024 | Standardized model comparison |

---

## Summary: The Full Picture in One Glance

```
PHASE               COMPUTE    DATA NEEDED       RESULT
-----               -------    -----------       ------
Tokenizer           Minimal    ~100GB text       Vocabulary (32K-128K tokens)
Data Pipeline       1-3 months Crawl data        Cleaned corpus (1T-20T tokens)
Pre-Training        95%+       1T-20T tokens     Base model (text completion)
Mid-Training        2-3%       100B-1T tokens    Extended context, domain skills
SFT                 <1%        10K-1M examples   Instruction-following assistant
Alignment           <1%        10K-200K pairs    Helpful & harmless behavior
Reasoning (RL)      1-2%       100K+ problems    Chain-of-thought reasoning
Evaluation          Minimal    Benchmark suites   Quality/safety assessment
Quantization        Minimal    ~128 calibration   4-bit model (4x compression)
Serving             Ongoing    User traffic       Production deployment
```

**The single most important lesson**: Pre-training is the foundation that
determines the model's ceiling. Everything after is about unlocking and
directing the capability that's already there, not adding new raw capability.

**The second lesson (2025)**: DeepSeek R1 showed that RLVR/GRPO can unlock
reasoning capabilities that appear to go beyond what's in the pre-training data.
This may require rethinking the "ceiling" metaphor.

**The third lesson (2026)**: The MoE architecture won. Every frontier model
(DeepSeek-V3.2, LLaMA 4, Qwen3, Kimi K2.5, gpt-oss) uses Mixture-of-Experts.
Native multimodality, million-token contexts, and hybrid thinking/non-thinking
modes are becoming standard features rather than differentiators. Open-weight
models (DeepSeek, Qwen3, LLaMA 4, Kimi K2, gpt-oss) now match or exceed
closed-source models on most benchmarks.

---

*Last updated: February 2026*
*Sources: Published technical reports from Meta, DeepSeek, Google, Alibaba,
HuggingFace, Ai2, Mistral, Microsoft, NVIDIA, EleutherAI, OpenAI, Anthropic,
Moonshot AI (Kimi), xAI (Grok), and others.*
*HuggingFace Hub data verified via MCP API.*
