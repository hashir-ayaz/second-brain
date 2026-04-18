# Embedding Model Quality & RAG Retrieval

## What is an Embedding?

When you store a chunk of text (like a transcript segment), the embedding model converts it into a **list of numbers** — a vector. For example:

```
"The importance of Zakat in Islam" → [0.12, -0.87, 0.34, 0.91, ...]
```

This vector represents the **meaning** of the sentence in mathematical space. Similar meanings = similar numbers = vectors that are close together.

---

## How RAG Retrieval Works

When you ask a question:
1. Your question gets converted to a vector (using the same model)
2. We compare it against all stored vectors using **cosine similarity** (a score from 0 to 1)
3. Chunks scoring above the threshold (e.g. 0.65) get passed to the LLM
4. The LLM answers using those chunks as context

The key insight: **both the question and the stored chunks must be embedded by the same model**. The quality of the match depends entirely on how well the model understands meaning.

---

## Why a Small Model Fails

Think of it like this analogy:

> Imagine you have a **colour-blind person** sorting paint swatches. They can tell some colours apart but miss many subtle differences. Now imagine a person with perfect colour vision doing the same job — they group similar shades much more accurately.

A **300M parameter model** has very limited capacity to understand nuance, especially for:
- **Urdu/Arabic text** — small models are mostly trained on English
- **Islamic terminology** — words like "Zakat", "Sadaqah", "Fard" have specific semantic relationships a small model doesn't know
- **Context within sentences** — it misses that "giving to the poor" and "Zakat" are related concepts

So when your question vector and a relevant chunk vector are computed, they end up **far apart** in vector space — even though they mean related things. The similarity score stays low (e.g. 0.3–0.5), never reaching the 0.65 threshold.

---

## Why Bigger Models Do Better

A large model (like BGE-M3 or Gemini) has seen vastly more data and has more parameters to encode nuanced meaning. It learns that:

```
"What is the importance of Zakat?"
        ↕ (similarity: 0.82)
"Zakat is the third pillar of Islam and obligatory on every Muslim..."
```

The vectors end up **genuinely close** because the model truly understands the semantic relationship — not just keyword overlap.

---

## The Dimension Factor

| Model | Params | Dimensions |
|-------|--------|------------|
| `embeddinggemma:300m` (current) | 300M | ~384–512 |
| `baai/bge-m3` | ~570M | 1,024 |
| `qwen/qwen3-embedding-8b` | 8B | ~4,096 |
| `google/gemini-embedding-001` | Unknown | 3,072 |

More dimensions = more "space" to encode subtle meaning. With 384 numbers, you can only capture rough meaning. With 4,096 numbers, you can encode fine-grained semantic detail — the difference between "recommended charity" and "obligatory charity" (Sadaqa vs Zakat).

---

## Visual Summary

```
Small model (300M):
  Question:  [0.1, 0.9, 0.2]          ← coarse representation
  Chunk:     [0.3, 0.6, 0.5]          ← similarity: 0.51 ❌ (below threshold)

Large model (8B):
  Question:  [0.1, 0.9, 0.2, 0.7, -0.3, ... x4096]   ← rich representation
  Chunk:     [0.1, 0.8, 0.3, 0.6, -0.4, ... x4096]   ← similarity: 0.83 ✅
```

---

## Key Takeaway

> The embedding model is the bottleneck of RAG quality — a small model produces vectors that poorly capture semantic meaning, causing relevant content to score below the retrieval threshold and never reach the LLM.

---

## Models We Evaluated (via OpenRouter)

| Model | Dimensions | Context | Cost/M tokens |
|-------|-----------|---------|---------------|
| `baai/bge-m3` | 1,024 | 8,192 | $0.01 |
| `qwen/qwen3-embedding-8b` | ~4,096 | 32,000 | $0.01 |
| `google/gemini-embedding-001` | 3,072 | 20,000 | $0.15 |
| `intfloat/multilingual-e5-large` | 1,024 | 512 | $0.01 |

**Recommended**: `baai/bge-m3` — multilingual (supports Urdu/Arabic), long context, cheap.
