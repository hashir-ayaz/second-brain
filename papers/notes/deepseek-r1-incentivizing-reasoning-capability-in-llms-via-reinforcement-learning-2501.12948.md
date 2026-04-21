- [ ] Read

# DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning

Paper: [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/pdf/2501.12948)  
ArXiv: `2501.12948`  
PDF version shown in the paper: `arXiv:2501.12948v2 [cs.CL] 4 Jan 2026`

## What This Paper Is About

This paper argues that strong reasoning behavior in large language models can be **incentivized directly through reinforcement learning**, without relying on human-labeled reasoning traces as the primary driver.

The paper introduces two closely related models:

- `DeepSeek-R1-Zero`: trained with **pure RL** starting from `DeepSeek-V3-Base`, with **no supervised fine-tuning before RL**.
- `DeepSeek-R1`: a more practical production-oriented model built with a **multi-stage pipeline** that adds cold-start data, SFT, rejection sampling, and a second RL stage so that the model becomes more readable, more aligned, and broader in capability.

The paper’s core message is:

- base models already contain latent reasoning potential,
- RL can unlock and amplify that potential,
- sophisticated reasoning patterns can emerge without explicitly supervising the reasoning process,
- but pure RL alone is not enough for a polished assistant, so additional post-training stages are needed.

## The Main Problem The Paper Is Addressing

The paper starts from a tension:

- chain-of-thought prompting and reasoning SFT work well,
- but they depend heavily on human-created demonstrations,
- those demonstrations may introduce human bias,
- and they may cap the model by forcing it to imitate human-like reasoning traces instead of discovering better strategies.

The authors therefore ask:

**Can a model learn better reasoning through self-evolution under RL, using only verifiable final-answer rewards?**

That question is the heart of the paper.

## High-Level Contribution

The paper contributes four main ideas:

1. It shows that a large model can develop strong reasoning behavior through **pure RL** with no SFT warm-start (`DeepSeek-R1-Zero`).
2. It shows that pure RL causes the emergence of behaviors like:
   - longer reasoning chains,
   - reflection,
   - verification,
   - revising earlier steps,
   - exploring alternatives.
3. It proposes a **multi-stage training pipeline** for `DeepSeek-R1` that keeps the reasoning gains while fixing practical issues such as readability, language consistency, and broader assistant quality.
4. It shows that reasoning capability can be transferred to smaller models through **distillation**.

## The Two Models: R1-Zero vs R1

## DeepSeek-R1-Zero

`DeepSeek-R1-Zero` is the paper’s purest experiment.

Key property:

- it starts from `DeepSeek-V3-Base`,
- it skips the conventional SFT phase,
- it is trained directly with GRPO-based RL on reasoning tasks.

Why this matters:

- the authors want to test whether RL alone can make reasoning emerge,
- they explicitly avoid imposing human-defined reasoning patterns before RL,
- they want to see the model’s “natural progression” under incentives.

## DeepSeek-R1

`DeepSeek-R1` is the more complete final model.

It is built because `R1-Zero`, while strong at reasoning, has practical problems:

- poor readability,
- language mixing,
- weaker general assistant behavior outside narrow reasoning settings.

So `DeepSeek-R1` adds:

- cold-start long-CoT data,
- RL for reasoning and language consistency,
- rejection sampling,
- another SFT stage mixing reasoning and non-reasoning data,
- a final RL stage that includes preference-style rewards.

## Core Idea In Plain English

The paper’s logic can be summarized like this:

1. Give the model hard verifiable reasoning tasks.
2. Score only whether the final answer is correct and properly formatted.
3. Let the model explore many candidate solutions.
4. Use RL to favor trajectories that end correctly.
5. Watch the model gradually invent more effective reasoning behaviors on its own.

The paper claims this leads to emergent reasoning strategies rather than merely copied ones.

## GRPO: The RL Algorithm Used

The paper uses `Group Relative Policy Optimization (GRPO)`.

For each question `q`, GRPO samples a group of outputs:

`{o_1, o_2, ..., o_G}`

from the old policy, computes rewards for those outputs, and then optimizes the policy using:

- a clipped policy objective,
- group-relative advantages,
- a KL regularization term against a reference policy.

The advantage for output `i` is:

`A_i = (r_i - mean(r_1, ..., r_G)) / std(r_1, ..., r_G)`

So the important intuition is:

- outputs are judged relative to other outputs in the same sampled group,
- better outputs get higher relative advantage,
- the policy is pushed toward comparatively better reasoning trajectories.

The paper positions GRPO as simpler and cheaper than PPO for this setting.

## Why GRPO Matters In This Paper

The paper uses GRPO for both `DeepSeek-R1-Zero` and `DeepSeek-R1`.

The reason GRPO matters here is not just the formula, but what it enables:

- large-scale RL for long reasoning traces,
- training without a separate value model in the style of PPO,
- efficient optimization of long-output reasoning models.

In the supplementary comparison, the paper argues that GRPO is better suited than PPO for long chain-of-thought settings because PPO’s KL treatment can implicitly penalize longer responses, while GRPO makes it easier for response length to grow.

## DeepSeek-R1-Zero Training Setup

The paper reports the following training choices for `DeepSeek-R1-Zero`:

- learning rate: `3e-6`
- KL coefficient: `0.001`
- rollout sampling temperature: `1`
- outputs sampled per question: `16`
- max output length before step `8.2k`: `32,768` tokens
- max output length after step `8.2k`: `65,536` tokens
- total training steps: `10,400`
- total training epochs: `1.6`
- each step uses `32` unique questions
- effective training batch size: `512`
- reference model updated every `400` steps
- each rollout generates `8,192` outputs
- rollouts are split into `16` mini-batches
- only one inner epoch is used

The paper explicitly notes that after the max output length is increased at `8.2k` steps, both:

- performance,
- and response length

show a significant jump.

## Prompt Template For R1-Zero

The paper uses a very simple structural template:

- the assistant first thinks,
- then gives the answer,
- reasoning is inside `<think>...</think>`,
- final answer is inside `<answer>...</answer>`.

The important point is that the authors intentionally keep the constraint minimal:

- they require structure,
- but avoid content-specific reasoning supervision,
- so they can observe natural RL-driven evolution.

## Reward Design For R1-Zero

The reward system for `DeepSeek-R1-Zero` is rule-based and has two parts:

1. `accuracy reward`
2. `format reward`

### Accuracy Reward

This checks whether the answer is actually correct.

Examples given by the paper:

- for math: verify deterministic answers in a specified format,
- for coding: compile and run against predefined test cases.

### Format Reward

This rewards the required output structure:

- reasoning must be inside `<think>...</think>`.

### Combined Reward

The paper defines:

`Reward_rule = Reward_acc + Reward_format`

and says the two components are combined with the **same weight**.

## Why They Avoid Neural Reward Models For Reasoning

The paper explicitly says it does **not** use neural reward models for reasoning tasks, whether:

- outcome-based,
- or process-based.

The stated reasons are:

- neural reward models are vulnerable to reward hacking during large-scale RL,
- retraining them adds substantial compute cost,
- they add extra complexity to the training pipeline.

This is an important philosophical choice in the paper: for verifiable reasoning tasks, the authors prefer direct rule-based verification.

## What Emerges During R1-Zero Training

One of the most important claims in the paper is that sophisticated reasoning behaviors emerge naturally.

The paper says that during training, `DeepSeek-R1-Zero` increasingly shows:

- reflective reasoning,
- systematic exploration of alternative solutions,
- self-verification,
- revising previous reasoning,
- longer and more deliberate thinking.

The paper links these behaviors to improved performance on verifiable tasks like math and coding.

## The “Aha Moment”

One of the most memorable examples in the paper is the “aha moment” in Table 2.

The model is solving a math problem and begins with one line of attack, then suddenly interrupts itself with:

`"Wait, wait. Wait."`

It then reevaluates the derivation step by step.

Why this matters:

- the paper treats this as evidence of a shift in reasoning pattern,
- the model is not just outputting a long chain of text,
- it is showing a form of self-correction and reflective restart.

The paper also says this “aha moment” is associated with a sudden increase in the use of the word `wait` during reflections.

## Training Dynamics Of R1-Zero

The paper reports two major training dynamics:

1. AIME performance rises strongly over training.
2. Response length grows strongly over training.

The reported AIME 2024 numbers for `DeepSeek-R1-Zero`:

- starts at `15.6%` pass@1,
- reaches `77.9%` pass@1,
- and with self-consistency decoding improves further to `86.7%`.

The paper also reports that response length steadily increases over training.

Its interpretation is:

- the model “naturally learns to solve reasoning tasks with more thinking time,”
- long CoT is not directly taught,
- it emerges because the RL setup rewards final correctness and the model discovers that longer internal reasoning often helps.

## The Big Lesson From R1-Zero

The paper’s main scientific point from `R1-Zero` is:

**large-scale RL alone can cause the emergence of strong reasoning behavior, including self-reflection and longer deliberate reasoning chains.**

This is the conceptual center of the paper.

## Why R1-Zero Is Not Enough

Despite its strong reasoning results, the paper says `DeepSeek-R1-Zero` has several serious practical issues:

- poor readability,
- language mixing, especially English and Chinese,
- narrow focus on reasoning tasks,
- weaker performance on broader writing and open-domain QA behaviors.

This motivates the final `DeepSeek-R1` pipeline.

## The Multi-Stage Pipeline Of DeepSeek-R1

The paper’s Figure 2 shows a four-stage pipeline.

In plain language:

1. Create a small amount of **cold-start long-CoT SFT data**.
2. Run **reasoning-focused RL** with rule-based reward and language-consistency pressure.
3. Use **rejection sampling + SFT** on both reasoning and non-reasoning data.
4. Run a final **general RL stage** with mixed rewards, including preference-related objectives.

The paper names intermediate checkpoints:

- `R1-Dev1`
- `R1-Dev2`
- `R1-Dev3`
- final `R1`

## Stage 1: Cold Start

The paper says it collects **thousands of cold-start examples** with:

- conversational,
- human-aligned,
- first-person,
- reflective,
- verification-oriented reasoning.

Important qualities the authors say they wanted in cold-start data:

- start by understanding the problem,
- then reason in detail,
- include reflection and verification,
- use first-person perspective,
- maintain language consistency.

The paper is careful to warn that vivid reasoning style should not be mistaken for real human-like intelligence. It says these patterns primarily reflect engineered heuristics for user experience.

## Stage 2: RL For Reasoning And Language Consistency

After cold-start SFT, RL is applied again to improve:

- reasoning performance,
- conversational thinking process,
- language consistency.

This is what turns the early assistant-like reasoning style into a stronger reasoning model with better practical behavior than `R1-Zero`.

## Stage 3: Rejection Sampling And SFT

Then the system does another supervised phase that mixes:

- reasoning data,
- and non-reasoning data.

The paper says this stage helps the model:

- keep reasoning strength,
- while also becoming better at general writing and broader language generation tasks.

## Stage 4: Final RL For All Scenarios

The final RL stage mixes:

- reasoning-oriented data,
- general-purpose data,
- model-based preference rewards.

The purpose is to improve:

- helpfulness,
- harmlessness,
- instruction-following,
- and overall assistant quality,

while preserving reasoning capability.

## Model-Based Rewards In The Later R1 Stages

For general data, the paper uses reward models inspired by the `DeepSeek-V3` pipeline.

Two kinds are described:

- a helpfulness reward model,
- a safety reward model.

### Helpfulness Reward Model

The paper says it focuses only on the **final summary** of the model response, to avoid interfering too much with the underlying reasoning process.

Preference pairs are created by prompting `DeepSeek-V3`, with multiple judgments to reduce positional bias, and only sufficiently separated pairs are retained.

### Safety Reward Model

This evaluates the **entire response**, including both reasoning process and summary, to detect harmful content, risks, or bias.

The paper reports:

- `106,000` prompts with safe/unsafe annotation for the safety reward model.

## RL Data Used In The R1 Pipeline

The supplementary data recipe gives the RL data categories:

| Data Type | # Prompts | Question Type | Output Type |
| --- | ---: | --- | --- |
| Math | 26K | Quantitative Reasoning | Number / Expression / Equation |
| Code | 17K | Algorithm and Bug Fixing | Code Solution |
| STEM | 22K | Multi-Choice | Option |
| Logic | 15K | Choice / Quantitative Reasoning | Option / Number |
| General | 66K | Helpfulness / Harmlessness | Ranked Responses |

This split is important because it shows that `DeepSeek-R1` is not trained only on math and coding; the final stages include broader assistant-oriented data.

## SFT Data Used In The R1 Pipeline

The paper reports about `804,745` supervised samples in the SFT stage:

| Domain | Num Samples | Avg Rounds | Avg Tokens |
| --- | ---: | ---: | ---: |
| Math | 395,285 | 1.0 | 6094.2 |
| Code | 211,129 | 1.1 | 7435.7 |
| STEM | 10,124 | 1.0 | 4928.8 |
| Logic | 10,395 | 1.0 | 2739.0 |
| General | 177,812 | 1.1 | 1419.8 |
| Total | 804,745 | 1.0 | 5355.3 |

The paper explicitly notes that most of this data is **single-turn**, and says that this may limit multi-turn conversational capability.

## Distillation Setup

The paper also distills `DeepSeek-R1` into smaller models.

Important details:

- distillation uses `800,000` samples generated with `DeepSeek-R1`,
- the distilled models use **SFT only**, without an RL stage,
- each distilled model is fine-tuned for `2–3` epochs,
- maximum context length is `32,768`,
- batch size is `64`.

Reported distilled models:

- `DeepSeek-R1-Distill-Qwen-1.5B`
- `DeepSeek-R1-Distill-Qwen-7B`
- `DeepSeek-R1-Distill-Qwen-14B`
- `DeepSeek-R1-Distill-Qwen-32B`
- `DeepSeek-R1-Distill-Llama-8B`
- `DeepSeek-R1-Distill-Llama-70B`

Base models and initial learning rates reported by the paper:

- Qwen2.5-Math-1.5B -> `1e-4`
- Qwen2.5-Math-7B -> `8e-5`
- Qwen2.5-14B -> `7e-5`
- Qwen2.5-32B -> `6e-5`
- Llama-3.1-8B -> `5e-5`
- Llama-3.3-70B-Instruct -> `2e-5`

## Experimental Results Across Development Stages

Table 3 is one of the most important tables in the paper because it shows what each training stage contributes.

The stages compared are:

- `R1-Zero`
- `R1-Dev1`
- `R1-Dev2`
- `R1-Dev3`
- final `R1`

## English / General Benchmarks

Selected results from Table 3:

| Benchmark | R1-Zero | Dev1 | Dev2 | Dev3 | R1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| MMLU | 88.8 | 89.1 | 91.2 | 91.0 | 90.8 |
| MMLU-Redux | 85.6 | 90.0 | 93.0 | 93.1 | 92.9 |
| MMLU-Pro | 68.9 | 74.1 | 83.8 | 83.1 | 84.0 |
| DROP | 89.1 | 89.8 | 91.1 | 88.7 | 92.2 |
| IF-Eval | 46.6 | 71.7 | 72.0 | 78.1 | 83.3 |
| GPQA Diamond | 75.8 | 66.1 | 70.7 | 71.2 | 71.5 |
| SimpleQA | 30.3 | 17.8 | 28.2 | 24.9 | 30.1 |
| FRAMES | 82.3 | 78.5 | 81.8 | 81.9 | 82.5 |
| AlpacaEval2.0 | 24.7 | 50.1 | 55.8 | 62.1 | 87.6 |
| ArenaHard | 53.6 | 77.0 | 73.2 | 75.6 | 92.3 |

## Code Benchmarks

| Benchmark | R1-Zero | Dev1 | Dev2 | Dev3 | R1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LiveCodeBench | 50.0 | 57.5 | 63.5 | 64.6 | 65.9 |
| Codeforces Percentile | 80.4 | 84.5 | 90.5 | 92.1 | 96.3 |
| Codeforces Rating | 1444 | 1534 | 1687 | 1746 | 2029 |
| SWE Verified | 43.2 | 39.6 | 44.6 | 45.6 | 49.2 |
| Aider-Polyglot | 12.2 | 6.7 | 25.6 | 44.8 | 53.3 |

## Math Benchmarks

| Benchmark | R1-Zero | Dev1 | Dev2 | Dev3 | R1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| AIME 2024 | 77.9 | 59.0 | 74.0 | 78.1 | 79.8 |
| MATH-500 | 95.9 | 94.2 | 95.9 | 95.4 | 97.3 |
| CNMO 2024 | 88.1 | 58.0 | 73.9 | 77.3 | 78.8 |

## Chinese Benchmarks

| Benchmark | R1-Zero | Dev1 | Dev2 | Dev3 | R1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| CLUEWSC | 93.1 | 92.8 | 92.6 | 91.6 | 92.8 |
| C-Eval | 92.8 | 85.7 | 91.9 | 86.4 | 91.8 |
| C-SimpleQA | 66.4 | 58.8 | 64.2 | 66.9 | 63.7 |

## What Table 3 Means

The paper’s interpretation of the developmental stages is:

### Dev1 vs R1-Zero

`Dev1` improves:

- instruction following,
- alignment,
- usability.

But because the cold-start dataset is limited, it can **hurt raw reasoning performance**, especially on AIME.

This is a very important lesson from the paper:

- adding human-aligned behavior can help usability,
- but it can also partially suppress pure reasoning performance if not done carefully.

### Dev2

`Dev2` restores and improves reasoning performance through reasoning-oriented RL.

The paper explicitly says the strongest gains here appear on:

- code generation,
- mathematical problem solving,
- STEM-heavy tasks.

### Dev3

`Dev3` benefits from mixing reasoning and non-reasoning SFT data.

The paper says this improves:

- general language generation,
- writing,
- engineering-oriented coding tasks.

### Final R1

The final RL stage gives the biggest gains in:

- instruction following,
- user preference benchmarks,
- general assistant behavior.

The paper specifically states that from `Dev3` to final `R1`:

- `AlpacaEval 2.0` improves by `25%`,
- `ArenaHard` improves by `17%`.

## Comparison Against Other Models

The paper compares `DeepSeek-R1` against:

- Claude-3.5-Sonnet-1022
- GPT-4o-0513
- DeepSeek-V3
- OpenAI-o1-mini
- OpenAI-o1-1217

Selected values from Table 8:

| Benchmark | Claude-3.5 Sonnet | GPT-4o | DeepSeek-V3 | o1-mini | o1-1217 | DeepSeek-R1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MMLU | 88.3 | 87.2 | 88.5 | 85.2 | 91.8 | 90.8 |
| MMLU-Pro | 78.0 | 72.6 | 75.9 | 80.3 | - | 84.0 |
| DROP | 88.3 | 83.7 | 91.6 | 83.9 | 90.2 | 92.2 |
| GPQA Diamond | 65.0 | 49.9 | 59.1 | 60.0 | 75.7 | 71.5 |
| FRAMES | 72.5 | 80.5 | 73.3 | 76.9 | - | 82.5 |
| AlpacaEval2.0 | 52.0 | 51.1 | 70.0 | 57.8 | - | 87.6 |
| ArenaHard | 85.2 | 80.4 | 85.5 | 92.0 | - | 92.3 |
| LiveCodeBench | 38.9 | 32.9 | 36.2 | 53.8 | 63.4 | 65.9 |
| Codeforces Percentile | 20.3 | 23.6 | 58.7 | 93.4 | 96.6 | 96.3 |
| SWE Verified | 50.8 | 38.8 | 42.0 | 41.6 | 48.9 | 49.2 |
| Aider-Polyglot | 45.3 | 16.0 | 49.6 | 32.9 | 61.7 | 53.3 |
| AIME 2024 | 16.0 | 9.3 | 39.2 | 63.6 | 79.2 | 79.8 |
| MATH-500 | 78.3 | 74.6 | 90.2 | 90.0 | 96.4 | 97.3 |
| CNMO 2024 | 13.1 | 10.8 | 43.2 | 67.6 | - | 78.8 |

## How The Paper Interprets These Results

The paper makes several comparison claims:

1. `DeepSeek-R1` is clearly stronger than `DeepSeek-V3` on reasoning-heavy benchmarks.
2. On math, `DeepSeek-R1` is described as **on par with OpenAI-o1-1217**.
3. On coding algorithm tasks like `LiveCodeBench` and `Codeforces`, reasoning-focused models dominate.
4. On engineering-oriented coding tasks, `OpenAI-o1-1217` is stronger on `Aider`, while `DeepSeek-R1` is roughly comparable on `SWE Verified`.
5. `DeepSeek-R1` is especially strong on user-preference-style evaluations like `AlpacaEval2.0` and `ArenaHard`.

## Human Comparison Discussion In The Paper

The paper also compares `DeepSeek-R1`, `DeepSeek-R1-Zero`, and human participants on:

- AIME,
- Codeforces,
- GPQA.

Its main observations:

- `DeepSeek-R1` exceeds the **average human competitor** on AIME.
- `DeepSeek-R1` outperforms `96.3%` of human participants on Codeforces.
- On GPQA, PhD-level humans with web access remain stronger than `DeepSeek-R1`.

The paper suggests that web access could potentially narrow this GPQA gap.

## Chatbot Arena Result Mentioned In The Paper

The paper reports that as of **January 24, 2025**, `DeepSeek-R1` shared first place on ChatbotArena’s style control setting alongside:

- OpenAI-o1
- Gemini-Exp-1206

The paper presents this as a major milestone for an open-source model under the MIT license.

## Distillation Results

The distilled models are one of the paper’s most practically important contributions.

Selected distilled-model results from Table 15:

| Model | AIME 2024 pass@1 | AIME cons@64 | MATH-500 | GPQA | LiveCodeBench | Codeforces Rating |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GPT-4o-0513 | 9.3 | 13.4 | 74.6 | 49.9 | 32.9 | 759 |
| Claude-3.5-Sonnet-1022 | 16.0 | 26.7 | 78.3 | 65.0 | 38.9 | 717 |
| R1-Distill-Qwen-1.5B | 28.9 | 52.7 | 83.9 | 33.8 | 16.9 | 954 |
| R1-Distill-Qwen-7B | 55.5 | 83.3 | 92.8 | 49.1 | 37.6 | 1189 |
| R1-Distill-Qwen-14B | 69.7 | 80.0 | 93.9 | 59.1 | 53.1 | 1481 |
| R1-Distill-Qwen-32B | 72.6 | 83.3 | 94.3 | 62.1 | 57.2 | 1691 |
| R1-Distill-Llama-8B | 50.4 | 80.0 | 89.1 | 49.0 | 39.6 | 1205 |
| R1-Distill-Llama-70B | 70.0 | 86.7 | 94.5 | 65.2 | 57.5 | 1633 |

## What The Paper Concludes About Distillation

The paper argues that:

- straightforward distillation from `DeepSeek-R1` works surprisingly well,
- even a `1.5B` distilled model can beat strong non-reasoning baselines on some math benchmarks,
- for smaller architectures, distillation can be more effective than trying to apply RL directly.

This is one of the most practically useful findings in the paper:

**reasoning can be transferred efficiently through supervised distillation from a strong reasoning teacher.**

## Test-Time Compute Scaling

The supplementary analysis adds an important finding: `DeepSeek-R1` scales test-time compute based on difficulty.

The paper reports:

- on a 2024 competition-math problem set, `DeepSeek-R1` gets `61.8%` pass@1,
- it uses an average of `8,793` thinking tokens per problem,
- it uses fewer than `7,000` thinking tokens on easier problems,
- and more than `18,000` thinking tokens on the hardest ones.

The interpretation:

- the model adaptively allocates more reasoning effort to harder problems,
- instead of using a fixed budget.

This is a very important conceptual point in the paper: reasoning models can scale performance by scaling internal thinking length on harder tasks.

## Majority Voting And Self-Consistency

The paper also discusses classical test-time scaling methods such as majority voting.

For `DeepSeek-R1` on AIME 2024:

- pass@1 = `79.8`
- pass@64 / consensus improves further, with the paper reporting `90.0` pass@64 and majority voting boosting accuracy to `86.7`

For `GPT-4o`, the paper says majority voting across `64` samples only raises AIME from:

- `9.3%` to `13.4%`

The paper’s interpretation is that reasoning models benefit from long self-correcting chains in a way that non-reasoning models do not. Independent sampling cannot close that gap by itself.

## Latest Math Competition Results Reported

The supplementary section reports performance on recent competitions:

| Model | AMC 12 2024 | AIME 2025 | USAMO Index |
| --- | ---: | ---: | ---: |
| Human Participants | 61.7 | 6.2 / 15 | 123.7 |
| GPT-4o 0513 | 84.0 | 2.0 / 15 | 104.0 |
| DeepSeek-V3 | 98.3 | 3.3 / 15 | 131.3 |
| OpenAI o1-1217 | 141.0 | 12.0 / 15 | 261.0 |
| DeepSeek-R1 | 143.7 | 11.3 / 15 | 256.7 |

The paper notes that this score exceeds the USAMO qualification threshold.

## Important Conceptual Lessons From The Paper

## 1. RL Can Produce Reasoning, Not Just Fine-Tune It

This is the paper’s headline claim.

The authors argue that they are not merely polishing a pre-existing chain-of-thought behavior with supervised data. They are showing that RL itself can produce:

- longer reasoning,
- reflection,
- self-correction,
- strategy adaptation.

## 2. Verifiers Matter More Than Human Reasoning Labels

The conclusion section explicitly says the key ingredients are:

- hard reasoning questions,
- a reliable verifier,
- enough RL compute.

The paper believes those ingredients matter more than large-scale human annotation for unlocking reasoning.

## 3. Pure RL Works Scientifically, But Not Product-Wise

`R1-Zero` proves the scientific point.

But the final product model still needs:

- cold-start reasoning data,
- language consistency,
- preference alignment,
- non-reasoning SFT,
- and a broader RL stage.

So the paper’s real practical message is not “pure RL is enough for everything.” It is closer to:

**pure RL is enough to make reasoning emerge, but not enough to make a polished assistant.**

## 4. Distillation Is Crucial

The paper strongly suggests that for small and medium models:

- distillation is an efficient way to inherit reasoning capability,
- and it may be better than trying to reproduce the full RL pipeline directly.

## 5. Reasoning Models Scale Test-Time Compute Differently

The model is not just sampling more answers.

Instead, it often:

- thinks longer,
- revises itself,
- adjusts compute based on difficulty.

That is a different test-time scaling behavior than ordinary majority voting.

## Limitations Reported By The Paper

The paper gives a clear limitations section.

### 1. Structured Output And Tool Use

The paper says `DeepSeek-R1` is still weaker than some existing models at structured output, and it cannot yet use tools like:

- search engines,
- calculators.

The authors believe this is addressable because RL environments for those abilities are feasible to build.

### 2. Token Efficiency

The model often reasons too long.

The paper explicitly mentions:

- overthinking on simpler questions,
- room for better token efficiency.

### 3. Language Mixing

The model is optimized mainly for:

- Chinese,
- English.

As a result, it may mix languages on other-language inputs.

### 4. Prompt Sensitivity

The paper says `DeepSeek-R1` is **sensitive to prompting**.

A very important practical recommendation from the paper:

- few-shot prompting consistently hurts performance,
- zero-shot prompting is recommended,
- users should describe the problem directly and specify the output format.

### 5. Software Engineering Limitations

The paper says large-scale RL was not applied extensively to software engineering tasks because the evaluations are too slow.

This is given as the reason `DeepSeek-R1` does not improve as dramatically over `DeepSeek-V3` on software engineering benchmarks.

### 6. Reward Hacking

The paper openly acknowledges a major RL problem:

- pure RL depends on reliable reward signals,
- if the reward is model-based rather than rule-based, the policy may learn to exploit the reward model,
- this makes writing-style tasks and other hard-to-verify domains more difficult for pure RL.

This is one of the most important caveats in the whole paper.

## Safety And Ethics Notes

The paper explicitly warns that better reasoning can also improve harmful capabilities if misused.

Examples mentioned:

- jailbreak attacks,
- dangerous plans such as explosive manufacturing procedures,
- better operational feasibility of harmful outputs.

The paper says:

- the inherent safety level of `DeepSeek-R1` is generally moderate,
- and roughly comparable to `GPT-4o (2024-05-13)`,
- while coupling it with a risk-control system raises safety substantially.

## Practical Usage Recommendations Directly Implied By The Paper

Grounded in the paper’s own findings, the practical takeaways are:

1. Use `zero-shot` prompts rather than few-shot prompts for `DeepSeek-R1`.
2. If the task is verifiable, rule-based rewards are preferable to neural reward models for large-scale RL.
3. For small models, distilling from a strong reasoning teacher is highly effective.
4. If a domain lacks a reliable verifier, scaling pure RL remains difficult.
5. Tool use is a promising next frontier for this line of work.

## What To Remember Most

If I compress the paper into the few ideas most worth remembering, they are:

1. `DeepSeek-R1-Zero` is the clean demonstration that **pure RL can make reasoning emerge**.
2. The emergent behaviors are not just longer outputs; they include:
   - reflection,
   - self-verification,
   - backtracking,
   - strategy change.
3. `DeepSeek-R1` shows that to turn that raw reasoning ability into a strong assistant, you need a **multi-stage pipeline** with:
   - cold start,
   - RL,
   - rejection sampling,
   - mixed SFT,
   - final preference-aware RL.
4. Distillation is one of the paper’s most practical results because it transfers reasoning strength to much smaller models.
5. Reliable verifiers are central. The paper believes that verifier-backed RL is the key path for many future reasoning advances.

## Final Takeaway

The paper’s central claim is not just that RL improves reasoning a bit. It is stronger:

**with the right verifier and enough compute, RL can itself be the mechanism that brings out advanced reasoning behavior in LLMs.**

At the same time, the paper is careful to show that a usable frontier assistant still requires more than pure RL alone. `DeepSeek-R1` is therefore best understood as a combination of two stories:

- a scientific story about emergent reasoning under pure RL,
- and an engineering story about how to turn that emergence into a practical model.
