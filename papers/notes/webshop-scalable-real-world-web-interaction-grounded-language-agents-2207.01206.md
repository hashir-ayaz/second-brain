- [ ] Read

# WebShop: Towards Scalable Real-World Web Interaction with Grounded Language Agents

**Paper:** Yao, Chen, Yang, Narasimhan — Princeton NLP Group  
**Venue:** NeurIPS 2022  
**ArXiv:** 2207.01206v4  
**Project site:** https://webshop-pnlp.github.io

---

## Why This Paper Matters (Big Picture)

Most RL benchmarks for language agents either:
1. Use **toy environments** (Atari, GridWorld) with no natural language
2. Use **real websites** but require expensive human feedback in the loop
3. Use **NLP tasks** (QA, classification) that are static — no interaction

WebShop fills the gap: a **large-scale, realistic, interactive e-commerce environment** where:
- The task instruction is natural language ("I want a small portable folding desk with khaki finish under $140")
- The agent navigates web pages, searches, reads product info, and buys
- Rewards are computed **automatically** — no human evaluator needed
- Everything is grounded in **1.18 million real Amazon products**

This is directly relevant to learning RL for AI agents because it shows how to:
- Formulate a real-world task as a POMDP
- Design a reward function that doesn't need humans at evaluation time
- Train agents with IL + RL on a language-grounded interactive task
- Evaluate sim-to-real transfer

---

## 1. The Core Problem

### What is "grounding"?
A language model is **grounded** when its words connect to real-world entities and actions, not just statistical patterns. For example:
- Ungrounded: GPT-3 answers "what's a good laptop?" by predicting likely tokens
- Grounded: A WebShop agent finds a laptop matching specific constraints by actually navigating a website

### The gap this paper addresses
| Requirement | Game/NLP Benchmarks | Real Websites | WebShop |
|---|---|---|---|
| Rich natural language | Partial | Yes | Yes |
| Scalable (no human in loop) | Yes | No | Yes |
| Automatic reward | Yes | No | Yes |
| Long-horizon interaction | Partial | Yes | Yes |
| Realistic product catalog | No | Yes | Yes |

---

## 2. The WebShop Environment

### 2.1 The Task

An agent is given a **natural language instruction** like:
> "Can you find me a pair of black-and-blue sneaker that is good in rain weather? I want it to have puffy soles, and price less than 90 dollars."

The agent must:
1. Navigate to the search page
2. Type a search query
3. Browse results
4. Open product pages
5. Read descriptions and reviews
6. Select the right options (size, color)
7. Click "Buy Now"

### 2.2 Formal POMDP Definition

WebShop is formalized as a **Partially Observable Markov Decision Process (POMDP)**:

```
(S, A, T, R, U, O)

S  = state space (web pages)
A  = action space (search/choose)
T  = deterministic transition function: S × A → S
R  = reward function: S × A → [0, 1]
U  = instruction space (natural language goals)
O  = observation space (what the agent actually sees)
```

**Why POMDP and not MDP?** Because the agent can't see everything — product attributes used for reward are hidden from the agent. The agent only sees what a real browser user would see.

### 2.3 State Space — The 4 Page Types

Every state `s ∈ S` is one of four web page types:

| Page Type | What It Contains | Agent Can Do |
|---|---|---|
| **Search** | Search bar | Type a search query |
| **Results** | List of 10 products per page, 50 total | Click a product title, go to next page, go back |
| **Item** | Product image, title, price, color/size options | Select options, view details, buy, go back |
| **Item-Detail** | Full description and overview text | Read, go back to item |

**Example trajectory** (from Figure 1A in paper):
1. Agent on Search page → types "portable folding desk khaki wood"
2. Agent on Results page → clicks "MENHG Folding Breakfast Tray Table"
3. Agent on Item page → clicks option "khaki"
4. Agent on Item-Detail page → reads description
5. Agent back on Item page → clicks "Buy Now" → receives reward

### 2.4 Action Space

Two action types:

```
search[Query]           — only available on the Search page
choose[Button_Text]     — available everywhere else
```

**Examples of choose actions:**
```
choose[Back to Search]
choose[Next]                        # go to next results page
choose[MENHG Folding Breakfast...]  # click a product title
choose[khaki]                       # select a color option
choose[Description]                 # open description tab
choose[Buy Now]                     # complete purchase
```

This is **high-level, semantic** action selection — the agent selects TEXT buttons, not pixel coordinates. This is more realistic than MiniWoB which uses low-level mouse clicks.

### 2.5 Observations — Two Modes

The environment has two parallel observation modes:

**HTML mode** (for humans):
- Full rendered webpage in browser
- Human studies collected here

**Simple mode** (for agents):
- Raw HTML stripped down to clickable elements in brackets
- Example:
  ```
  Instruction: I'm looking for a small portable folding desk...
  [btn] Back to Search [/btn]
  Page 1 (Total results: 50) [btn] Next [/btn]
  [btn] MENHG Folding Breakfast Tray Table [...] [/btn] $109.0
  [btn] KPSP Folding Study Desk [...] [/btn]
  ```
- Blue text = clickable, bold = currently selected action

All models are **trained and evaluated in simple mode**. The sim-to-real transfer is possible because any real web page can be converted to simple mode via a translator script.

### 2.6 Product Notation

Each product `y` has these components:
- `ȳ` — aggregated text (title + description + overview)
- `y_price` — price
- `Y_opt` — set of buying options (e.g., {black, khaki, white} for color)
- `I` — set of images
- `Y_att` — **hidden attributes** (extracted from text, used for reward only)

**Example:**  
For the folding desk: `Y_att = {steel pipe, no assembly, portable}`  
These are hidden from the agent but used to check if the agent bought the right product.

### 2.7 Instructions

Each instruction `u ∈ U` specifies:
- `U_att` — a subset of attributes the product must have
- `U_opt` — required buying options (e.g., color: blue)
- `u_price` — maximum price

**Example instruction construction:**
> Starting product: black-and-blue Nike sneaker, waterproof, soft sole, size 10, $85
> 
> Resulting instruction: "Can you find me a pair of black-and-blue sneaker that is good in rain weather? I want it to have puffy soles, and price less than 90 dollars."
> - `U_att = {waterproof, soft sole}`
> - `U_opt = {color: black and blue}`
> - `u_price = 90`

**Key insight:** Instructions are intentionally paraphrased — workers were told NOT to copy the product title. This forces language understanding, not just string matching.

### 2.8 Reward Function

The reward `r` is only given at the end of the episode (when the agent clicks Buy):

```
r = r_type × (|U_att ∩ Y_att| + |U_opt ∩ Y_opt| + 1[y_price ≤ u_price])
              ──────────────────────────────────────────────────────────────
                              |U_att| + |U_opt| + 1
```

Breaking this down:
- **Numerator:** How many required attributes matched + how many options matched + 1 if price is within budget
- **Denominator:** Total number of things that needed to match
- **`r_type`:** A multiplier based on product type matching (same broad category, same fine-grained category, similar title)

**`r_type` formula:**
```
r_type = 0    if TextMatch(y, y*) = 0        (completely wrong product type)
r_type = 0.1  if TextMatch(y, y*) < 0.1      (vaguely similar)
r_type = 0.5  if TextMatch > 0.2 AND c=1 AND f=1  (right category, close match)
r_type = 1    otherwise                       (right type)
```

**Why this reward design is clever:**
1. It's **fully automatic** — computable without human evaluation
2. It rewards **partial credit** — buying something in the right category with some right attributes gets reward > 0
3. The type multiplier prevents gaming — you can't score high by buying butter when you need beef
4. It's a **dense enough signal** to support RL training

**Evaluation metrics:**
- **Task Score** = 100 × average reward (captures partial credit, 0-100 range)
- **Success Rate (SR)** = fraction of episodes where r = 1.0 (perfect match)

---

## 3. Environment Implementation

### 3.1 Data Scale

| Component | Size |
|---|---|
| Products scraped | 1,181,436 from amazon.com |
| Categories | 5 (beauty, food, fashion, furniture, electronics) |
| Sub-categories used as queries | 313 |
| Unique attributes mined | 670 |
| Average attributes per product | 3.1 |
| Unique buying options | 842,849 |
| Instructions collected | 12,087 |
| Vocabulary size | 224,041 words |
| Avg product text length | 262.9 words |
| Human demonstrations | 1,600+ |

### 3.2 Search Engine

The search engine uses **BM25** (a TF-IDF based sparse retrieval method via Pyserini). Index built offline over product text (title + description + overview + options).

**Important finding:** If you directly search with the instruction text as a query, the target product appears in the top 10 results only 32.2% of the time, and is NOT found in the top 50 results over 50% of the time.

```
Rank 1-10  (top page):  32.2%
Rank 11-50 (pages 2-5): 11.7%
Not found  (rank 51+):  56.1%
```

This means **search query reformulation is critical** — the agent must learn to generate better queries than the raw instruction text.

### 3.3 Attribute Mining

Attributes are extracted from product text using **TF-IDF bigrams**:
1. Compute TF-IDF scores for all bigrams in each product category
2. Review top 200 bigrams per category
3. Keep only specific, human-understandable phrases
4. Assign them to products

An attribute must fit one of these semantic roles:
- `IsGoodFor` (e.g., "dry skin", "rain weather")
- `HasA` (e.g., "steel pipe")
- `WhichIs` (e.g., "waterproof")
- `IsA` (e.g., "portable")

Total: **670 unique attributes** in the pool.

### 3.4 Instruction Collection (Amazon Mechanical Turk)

Workers were shown a product (title, category, attributes, options) and asked to write a natural language instruction as if talking to a virtual shopping assistant.

**Guidelines:**
- Include at least one attribute tag
- Include at least one buying option
- Do NOT copy the entire product title
- Be natural, like talking to a smart AI
- Diversify language use

Result: 12,087 instructions with vocabulary size 9,036 words, avg length 15.9 words.

### 3.5 Human Demonstrations

- Collected in **HTML mode** (visual browser)
- 1,012 training trajectories for IL
- 54 development trajectories for hyperparameter tuning
- 500 test trajectories for final evaluation
- 13 workers recruited, top 7 used as "experts"
- Human expert score: **82.1 task score, 59.6% SR**
- Human average score: **75.5 task score, 50.0% SR**

---

## 4. Research Challenges in WebShop

The paper identifies 4 core challenges that make WebShop hard:

### Challenge 1: Search Query Generation
The agent must translate vague natural language instructions into effective search queries.  
Example: The instruction says "66 inches in width and 66 inches in height" but product descriptions use abbreviations like `66"w x 66"h`. A human reformulates the search by removing dimension terms and searching just for the product type.

### Challenge 2: Strategic Exploration
The agent needs to backtrack, compare multiple products, and not commit too early. Human experts visit an average of 11.3 states per episode vs. the IL+RL agent's 4.8 — humans explore significantly more.

### Challenge 3: Robust Language Understanding
Product pages contain noisy text, inconsistent formatting, abbreviated measurements, and jargon. The agent must match "waterproof" in an instruction to "IPX7 rated" in a product description.

### Challenge 4: Long-term Memory
Products viewed earlier need to be compared against later products. In Example 2 in Table 3, the human returns to the first product seen after exploring 5+ products — a form of episodic memory the current models lack.

---

## 5. Methods

### 5.1 Rule Baseline

**What it does:**
1. Uses the raw instruction text as the search query
2. Chooses and buys the first result without reading options

**Why it works at all:** BM25 is decent, so the first result is sometimes relevant.  
**Why it fails:** Can't handle options/attributes, can't reformulate queries, gets 45.6 score / 9.6% SR.

### 5.2 Imitation Learning (IL)

IL learns from human demonstrations: `D = {(observation, action)*}`.

Two separate models for the two action types:

#### Model A: Search Query Generation (BART)

The problem is framed as **conditional text generation**:
```
Input:  instruction u
Output: search query a = search[...]
```

**Architecture:** BART (seq2seq transformer, pre-trained on denoising tasks)

**Training data:** 1,421 instruction→search_query pairs extracted from 1,012 human trajectories.

**Loss:**
```
L_search = E_{u,a ~ D} [-log p_φ(a | u)]
```
(Standard cross-entropy / negative log-likelihood for sequence generation)

**At inference:** Generate top-5 queries via beam search, then randomly sample one. This encourages exploration diversity.

#### Model B: Choice Selection (BERT + Cross-Attention)

The problem is framed as **action scoring/selection**:
```
Input:  observation o (page text), action a (button text)
Output: score S(o, a)  — higher = better action to take
```

**Training data:** 9,558 `(observation, available_actions, chosen_action*)` triples from 1,012 human trajectories.

**Architecture (Figure 3 in paper):**

```
Image I  ──→  ResNet-50  ──→  512-dim  ──→  linear  ──→  768-dim ─┐
                                                                    concat
Instruction u ─┐                                                    │
               ├─→  BERT(12-layer)  ──→  token embeddings  ────────┘
Observation o ─┘              (weights shared)                      │
                                                               Attention Fusion Layer
Action a ──→  BERT(same weights)  ──→  token embeddings            │
                                           │                        │
                                     Cross-Attention ←─────────────┘
                                           │
                                      Mean Pool
                                           │
                                          MLP
                                           │
                                     S(o, a)  ∈ ℝ
```

**The policy:** Softmax over all action scores:
```
π_θ(a | o, A(o)) ∝ exp(W^T mean[cross-attn(BERT(o; θ), BERT(a; θ))])
```

**Training loss:**
```
L_choose = E_{o, A(o), a* ~ D'} [-log π_θ(a* | o, A(o))]
```

**Image handling:** ResNet-50 extracts 512-dim feature → linear layer → 768-dim → concatenated to BERT observation embedding.

**Full IL pipeline:**
- On Search page: BART generates top-5 queries, randomly pick one
- On all other pages: sample from π_θ(a | o, A(o)) (not always the argmax, to encourage exploration)

### 5.3 Reinforcement Learning (RL)

The RL model **fine-tunes the IL choice model** using online experience.

**Key design choices:**
1. **Do NOT RL-finetune the BART search model** — language drifting would hurt performance
2. **Freeze BART**, use it to generate top-10 candidate search queries
3. The RL policy selects from these 10 candidates on the Search page (treating them as discrete actions)
4. This bounds the search space and prevents language drift

**Algorithm: Policy Gradient (A2C variant)**

**Return-to-go:**
```
R_t = E_π[r_t + γR_{t+1}]
```
(discounted cumulative reward from timestep t)

**Value baseline:**
```
V(o) = W_v^T · BERT(o; θ)   (linear head on BERT)
```
The value function shares BERT weights with the policy. Parameterized by `{W_v, θ}`.

**Policy gradient loss:**
```
L_PG = E_π [-(R_t - V(o_t)) · log π(a_t | o_t, A(o_t))]
```

**Value loss (L2):**
```
L_value = (R_t - V(o_t))²
```

**Entropy loss (prevents collapse to deterministic policy):**
```
L_entropy = Σ_{a ∈ A(o_t)} π(a | o_t, A(o_t)) · log π(a | o_t, A(o_t))
```

**Total RL loss:**
```
L_RL = L_PG + L_value + L_entropy
```

**Training details:**
- 4 parallel environments
- 100,000 training steps
- BPTT every 8 steps
- Adam optimizer, lr = 1e-5 (Transformer) or 5e-4 (RNN)
- ~27 hours on RTX 3090 (20GB GPU) for Transformer

**Why warm-starting from IL matters:**  
Training RL directly from random BERT weights performs **worse than the rule baseline** (Table in §5.2). The domain shift from general language tasks to WebShop is too large without IL pre-training.

---

## 6. Experiments

### 6.1 Setup

- 12,087 total instructions split: 10,587 train / 1,000 dev / 500 test
- All models evaluated on same 500 test instructions
- Human performance also measured on all 500 test instructions
- Results averaged over 3 trials (different random seeds)

### 6.2 Main Results

| Model | Task Score | Success Rate |
|---|---|---|
| Rule Baseline | 45.6 | 9.6% |
| IL (w/o LP Choice) | 45.8 | 10.6% |
| IL (w/o LP Search) | 56.0 | 26.3% |
| IL | 59.9 | 26.3% |
| RL (from scratch) | 52.5 | 17.6% |
| RL (RNN) | 55.2 | 11.2% |
| **IL+RL** | **62.4** | **29.1%** |
| Human (average) | 75.5 | 50.0% |
| Human (expert) | 82.1 | 59.6% |

**LP = Language Pre-training** (using BERT/BART weights)

Key observations:
1. **LP is critical:** Without LP for Choice (IL w/o LP Choice), scores drop to rule-baseline level, confirming that pre-trained language representations are essential.
2. **Search quality matters:** Removing LP Search drops score by ~4 points.
3. **RL from scratch fails:** Even falls below rule baseline, showing domain shift is severe.
4. **IL+RL is best:** RL fine-tuning adds ~2.5 points over IL alone.
5. **Huge human-model gap:** Best model (29.1% SR) vs. human expert (59.6% SR) — massive room for improvement.

### 6.3 Detailed Score Breakdown

| Model | All | Att | Opt | Type | Price |
|---|---|---|---|---|---|
| Rule | 45.6 | 66.6 | 0.0 | 80.5 | 86.0 |
| IL | 59.9 | 69.3 | **45.2** | 86.4 | 86.4 |
| IL+RL | **62.4** | **74.0** | 38.9 | **89.7** | **88.7** |
| Human Expert | 82.1 | 81.8 | 73.9 | 97.7 | 97.7 |

Key observations:
- **Option score (Opt)** is the biggest bottleneck: Rule gets 0.0 (it never selects options), models get ~39-45, humans get 73.9
- RL improves Attribute and Type scores but slightly hurts Option score (becomes "greedier", less exploratory)
- Price score is high for all models — the search engine returns reasonably priced items by default

### 6.4 Trajectory Analysis (Table 2)

| | States | Items | Searches |
|---|---|---|---|
| Rule | 3.0 | 1.0 | 1.0 |
| IL | 9.4 | 1.6 | 1.3 |
| IL+RL | 4.5 | 1.0 | 1.0 |
| Human Expert | 11.3 | 1.9 | 1.4 |

**Effect of RL fine-tuning:** RL makes the agent more **greedy** — fewer states visited, fewer items checked, fewer searches. This improves some scores but hurts options. This is the classic **exploration-exploitation tradeoff** in RL.

### 6.5 Qualitative Example: Human vs. IL+RL

**Instruction 1:** "I want to find white blackout shades that are 66 inches in width and 66 inches in height. They need to be easy to install."

| Agent | Actions | Reward |
|---|---|---|
| Human | search[66 inches in width...] → not found → search[66 x 66 blackout shades] → choose correct item + opt | r=1.0 |
| IL+RL | search[white blackout shades 65 inches in width and 66 inches in height] → choose wrong item | r=0.2 |

The human **reformulates the search** when the first search fails. The model doesn't — it just uses the closest variant.

**Instruction 2:** "I need a gingko light and 20"x20" pillow cover that is hand painted"

| Agent | Actions | Reward |
|---|---|---|
| Human | searches → explores 5+ products → returns to first product → selects correct options | r=1.0 |
| IL+RL | search → choose first item → buy | r=0.25 |

The human uses **long-term memory** to return to the best option. The model has no memory across items.

### 6.6 Choice Oracle Experiment

To isolate the effect of search quality from choice quality:

A **Choice oracle** was constructed with access to hidden attributes and reward function. Given a search query, it exhaustively tries all products and options and always picks the best one.

Results with Choice oracle (Table 4):
| Search Strategy | Task Score | SR |
|---|---|---|
| Instruction text (rule) | 94.9 | 85.4% |
| IL BART generated | 94.5 | 84.2% |
| Human expert (first query) | 94.5 | 85.6% |
| Human expert (last query) | **95.5** | **87.8%** |

**Conclusion:** With perfect choice, even the dumb rule baseline achieves 85.4% SR. This confirms **option selection is the biggest bottleneck**, not search quality. The last human query is slightly better than the first, showing humans refine queries over time.

---

## 7. Zero-Shot Sim-to-Real Transfer

The paper deploys trained WebShop agents on **real Amazon and eBay websites** without any fine-tuning.

**Transfer procedure:**
1. Convert real web pages to simple mode format (2 minor code additions)
2. Run the agent
3. Manually score results using the reward formula

**Results (Table 5, 100 test instructions):**

| Model | Amazon Score/SR | eBay Score/SR |
|---|---|---|
| Rule | 45.8 / 19% | 31.7 / 7% |
| IL | 61.5 / 27% | 58.2 / 21% |
| **IL+RL** | **65.9 / 25%** | **62.3 / 21%** |
| Human | 88.2 / 65% | 79.7 / 40% |

**Key findings:**
1. IL+RL outperforms Rule by 20+ points on Amazon — meaningful transfer
2. Scores are **comparable to WebShop scores** despite domain shift in products and search engines
3. The Rule baseline actually does better on Amazon than WebShop (because Amazon's search engine is better than WebShop's BM25)
4. Humans are much faster on WebShop (< 8 seconds/episode) vs. real sites (815 seconds/episode)

**This demonstrates the practical value of WebShop** — agents trained in simulation can operate on real websites.

---

## 8. Ablation Studies

### Language Pre-training
- **Without BERT init for Choice model:** Score drops from 59.9 → 45.8 (near rule baseline). Language pre-training is essential.
- **Without BART for Search:** Score drops ~3 points, SR drops ~0 (search exploration less important than choice quality)

### Images
- Removing image features: Score 60.6 → 60.3 (minimal effect)
- Reason: Current instructions/rewards don't require visual matching
- Future work: Visual attributes (pattern, texture) would make images more important

### History/Memory
- Adding last 5 actions to observation: Score drops from 59.9 → 57.3
- Simple concatenation of history hurts. More sophisticated memory mechanisms needed.

### Sampling vs. Top-1
- IL with top-1 search: 61.96 score (better than random sampling 60.56)
- IL with top-1 choice: 45.10 (much worse — always taking argmax for choice collapses exploration)

### RL with RNN
- RL(RNN) achieves 55.2 score / 11.2% SR (vs. IL+RL: 62.4 / 29.1%)
- Much larger variance — less stable
- Transformer architecture matters for RL stability

---

## 9. Technical Implementation Details

### Architecture Details (Cross-Attention Layer)

The attention between observation token `o_i` and action token `a_j`:
```
α_{ij} = w₁ · o_i + w₂ · a_j + w₃ · (o_i ⊗ a_j)
```
where `⊗` is element-wise product.

The observation-contextualized vector for action token j:
```
ca_j = w₅ · leakyReLU(w₄ · [a_j, c_j, a_j ⊗ c_j, q ⊗ c_j])
```

Final action score:
```
S(o, a) = w₆ · (1/n_a) Σ_{j≤n_a} ca_j
```

### IL Training Details
- Batch size: 1 (with 32 gradient accumulation steps)
- Learning rate: 2×10⁻⁵
- Epochs: 10
- Hardware: RTX 2080, ~2 hours, ~10GB GPU memory

### RL Training Details
- Parallel environments: 4
- Training steps: 100,000
- BPTT every 8 steps
- Optimizer: Adam
- Learning rate: 1×10⁻⁵ (Transformer) / 5×10⁻⁴ (RNN)
- Hardware: RTX 3090 (~20GB), ~27 hours

---

## 10. Discussion & Future Directions

The paper identifies several promising directions to close the human-model gap:

### 1. Better Search Generation
- Current agents struggle with query reformulation and abbreviation handling
- Ideas: query reformulation with RL, differentiable search index, internet-augmented LLMs

### 2. Better Exploration
- Agents become too greedy after RL fine-tuning
- Ideas: curiosity-driven exploration (intrinsic rewards), multi-stage episodic control, go-explore

### 3. External Memory
- No mechanism to remember previously visited products
- Ideas: unsupervised predictive memory, hierarchical memory with time-travel

### 4. Better Semantic Matching
- Agents fail on "waterproof" ↔ "IPX7 rated" style paraphrases
- Ideas: pre-training on web text, web instruction-action mapping

### 5. Multi-modal Pre-training
- Images barely help currently, but product appearance matters for real shopping
- Ideas: OSCAR, SimVLM vision-language pre-training

---

## 11. Connection to RL Theory

This paper is a great example of how to implement RL for a real-world language task. Here's how the concepts connect:

### POMDP → Observation Design
The agent doesn't see hidden attributes `Y_att`, so it's a POMDP. The observation space `O` is designed to be rich enough (full page text) to enable decision-making without exposing what's used for reward computation.

### Reward Shaping
The reward function is a beautiful example of **automatic, dense, programmatic reward**:
- No sparse 0/1 (too hard to learn from)
- No human evaluator needed (scales to millions of episodes)
- Partial credit for partial matches (better gradient signal)
- Type multiplier prevents reward hacking (buying butter ≠ buying beef)

### Policy Gradient
The RL training uses the standard PG formula with a learned value baseline (Actor-Critic style). Key choices:
- **Value function shares BERT weights with policy** — efficient parameter use
- **Entropy regularization** prevents premature convergence
- **IL warm-start** avoids the cold-start problem common in language-conditioned RL

### Exploration-Exploitation
The paper clearly shows this tradeoff:
- IL with random sampling → explores more, option score better
- RL fine-tuning → more greedy, fewer options selected
- Solution: intrinsic bonuses, better exploration strategies

### Sim-to-Real Transfer
The fact that agents trained on WebShop work on real Amazon/eBay shows that:
- The simulated environment captures the essential structure
- The policy learned is general enough to generalize
- The simple mode abstraction is a valid inductive bias for web navigation

---

## 12. Summary Table

| Aspect | Details |
|---|---|
| Task | E-commerce shopping via natural language instruction |
| Environment | POMDP with 4 page types, search + choose actions |
| Data | 1.18M Amazon products, 12K instructions, 1.6K human demos |
| Reward | Automatic, programmatic, partial credit, range [0,1] |
| Best model | IL+RL: 62.4 score, 29.1% SR |
| Human expert | 82.1 score, 59.6% SR |
| Main gap cause | Option selection (agents score 39 vs human 74 on options) |
| Transfer | Zero-shot to real Amazon/eBay, similar performance |
| RL method | Policy gradient + value baseline + entropy, warm-started from IL |
| Key finding | IL pre-training is essential; RL from scratch fails |

---

## 13. Glossary

| Term | Definition |
|---|---|
| POMDP | Partially Observable MDP — agent can't see full state |
| Grounding | Connecting language to real-world entities/actions |
| BM25 | Best Match 25 — sparse TF-IDF based retrieval algorithm |
| BART | Bidirectional Auto-Regressive Transformer — seq2seq pre-trained model |
| BERT | Bidirectional Encoder Representations from Transformers — text encoder |
| ResNet-50 | Deep CNN for image feature extraction |
| IL | Imitation Learning — learning from human demonstrations |
| RL | Reinforcement Learning — learning from trial-and-error + reward |
| Policy gradient | RL algorithm that directly optimizes the policy via gradient ascent on expected reward |
| Return-to-go | Sum of discounted future rewards from timestep t |
| Value baseline | Learned estimate of expected return, used to reduce variance in PG |
| Entropy loss | Penalty for being too deterministic, encourages exploration |
| Sim-to-real | Transfer from simulated to real environment without fine-tuning |
| SR | Success Rate — fraction of episodes with perfect reward (r=1.0) |
| Task Score | Average reward × 100, captures partial credit |
| AMT | Amazon Mechanical Turk — crowdsourcing platform |
