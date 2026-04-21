- [ ] Read

# WebAgent-R1: Training Web Agents via End-to-End Multi-Turn Reinforcement Learning

Paper: `2505.16421v2.pdf`  
Title: *WebAgent-R1: Training Web Agents via End-to-End Multi-Turn Reinforcement Learning*  
Authors: Zhepei Wei, Wenlin Yao, Yao Liu, Weizhi Zhang, Qin Lu, Liang Qiu, Changlong Yu, Puyang Xu, Chao Zhang, Bing Yin, Hyokun Yun, Lihong Li  
Version in PDF: arXiv v2, 8 Oct 2025

## What This Paper Is About

This paper proposes an end-to-end reinforcement learning framework, `WebAgent-R1`, for training language-model web agents that interact with real web environments over multiple steps.

The main claim is that web agents benefit from:

- online, on-policy RL rather than offline or iterative off-policy RL,
- a behavior cloning warm start before RL,
- dynamic context compression to make long-horizon training feasible,
- parallel trajectory rollout to make multi-turn RL efficient,
- thinking-based prompting and increased interaction depth at test time.

The paper focuses on **text-only HTML-based web agents**, not screenshot-based agents.

## Why The Problem Is Hard

The paper argues that web tasks are difficult because:

- they are multi-turn and long-horizon,
- the environment changes after every action,
- early decisions affect later accessibility,
- observations are large because HTML pages can contain thousands of tokens,
- many tasks have multiple valid trajectories rather than a single fixed solution.

The paper gives an intuitive example: if an agent logs out and is then asked to edit a profile, off-policy training data collected from an older policy that never logged out may not teach the agent how to recover by logging back in. The authors use this to motivate **end-to-end on-policy RL**, where training data comes from the current policy interacting with the environment directly.

## Core Idea In Plain English

The system works in two stages:

1. First, train the model with supervised behavior cloning on expert web trajectories so it learns the action format and basic web skills.
2. Then, continue training with online multi-turn RL, where the model interacts with web environments, tries multiple trajectories in parallel, and gets a binary reward for success or failure.

The central idea is: **warm-start with demonstrations, then improve through trial-and-error in the real interaction loop.**

## Problem Formulation

The paper formulates the web task as a Partially Observable Markov Decision Process `(S, A, T, R)`.

- State `s_t`: the current webpage, represented as text-only HTML.
- Action `a_t`: a web operation from a predefined action space.
- Transition `T(s_{t+1} | s_t, a_t)`: how the page changes after the action.
- Reward `r_t in {0, 1}`: a binary outcome reward based on final task success.

The interaction continues until:

- the task is completed, or
- the maximum number of steps is reached.

## Web Environment And Action Space

The environment is `WebArena`, and evaluation uses `WebArena-Lite`.

Domains covered in WebArena-Lite:

- Reddit
- GitLab
- CMS
- Map
- Shopping

The action space includes:

- Click
- Right Click
- Type
- Search
- Hover
- Scroll Up / Scroll Down
- Press Enter
- Switch Tab
- Select Dropdown Option
- Wait
- Exit
- Go Backward / Go Forward

## Behavior Cloning Stage

Before RL, the policy is trained with supervised fine-tuning on expert demonstrations:

`L_BC = - E_{(h_t, a_t) ~ D} [log pi_theta(a_t | h_t)]`

where `h_t = (s_1, a_1, s_2, a_2, ..., s_t)` is the interaction history up to step `t`.

What behavior cloning is doing here:

- it teaches the agent the valid action space,
- it gives the model basic web interaction skills,
- it makes RL possible later by preventing the agent from starting from a state where it mostly emits malformed or useless actions.

One of the paper's strongest findings is that this warm-up stage is not optional in practice.

## The WebAgent-R1 RL Framework

The paper's RL system has four main ingredients:

1. End-to-end multi-turn online interaction with the web environment.
2. Dynamic context compression.
3. Multi-turn GRPO (`M-GRPO`).
4. Parallel trajectory rollout.

### 1. End-to-End Online Interaction

At each step, the model receives:

- the task instruction,
- the current HTML observation,
- the running interaction history.

It produces:

- a `<think> ... </think>` reasoning segment,
- an `<answer> ... </answer>` action segment.

A typical action looks like:

```text
<think> ... </think>
<answer> do(action="Click", element="7") </answer>
```

The loop continues until the model emits `exit(message=...)` or the step budget is exhausted.

### 2. Dynamic Context Compression

This is one of the most important engineering ideas in the paper.

Problem:

- each HTML observation can be very long,
- across many turns the context becomes too large,
- long-horizon RL becomes memory-heavy and can run out of memory.

Solution:

- keep the full current observation,
- compress older observations into a short placeholder such as `"Simplified HTML"`,
- keep the complete action history.

The history at step `t` is written as:

`h_t = (s'_1, a_1, s'_2, a_2, ..., s_t)`

where each earlier `s'_i` is a simplified representation of an earlier observation.

When a new observation `s_{t+1}` arrives after action `a_t`, the old current observation `s_t` is compressed into `s'_t`, and the new history becomes:

`h_{t+1} = (s'_1, a_1, s'_2, a_2, ..., s'_t, a_t, s_{t+1})`

Why this matters:

- the agent still remembers what actions it took,
- the current page is preserved in full detail,
- older pages are represented compactly,
- training becomes scalable.

The paper also notes that since the context changes dynamically, the loss mask must also be updated so loss is computed only on action tokens during `M-GRPO`.

### 3. Multi-Turn GRPO (M-GRPO)

The paper extends GRPO to the multi-turn setting and calls it `M-GRPO`.

For each task `q`:

- sample a group of trajectories `{tau_1, tau_2, ..., tau_G}`,
- compute rewards for those trajectories,
- normalize them into group-relative advantages,
- optimize the policy with a clipped objective and KL regularization.

The paper defines:

- `tau_i = {a_{i,1}, a_{i,2}, ..., a_{i,|tau_i|}}` as the action sequence of the `i`-th trajectory,
- `A_{i,j} = (r_i - mean(r)) / std(r)` as the group-relative advantage,
- `r = {r_1, r_2, ..., r_G}` as the group of rule-based rewards,
- `epsilon` as the clipping ratio,
- `beta` as the KL regularization coefficient.

The important conceptual point is not just the formula, but what it is doing:

- the agent compares trajectories against one another within the same task,
- successful trajectories get relatively higher advantage,
- the policy is improved directly from current-policy rollouts.

### 4. Parallel Trajectory Rollout

Generating many web trajectories is expensive because each one requires repeated browser interaction.

The solution is to create multiple independent browser instances:

`{E_1, E_2, ..., E_G}`

Each browser instance:

- starts from the same initial page,
- keeps its own state such as cookies,
- interacts independently with the agent,
- produces a different trajectory.

This gives the method:

- more diverse trajectories,
- faster group sampling for `M-GRPO`,
- better training efficiency.

## Reward Design

The reward is intentionally simple:

- `1` if the task succeeds,
- `0` otherwise.

The paper uses the environment's built-in rule-based reward functions and explicitly avoids training an outcome reward model. This is part of the paper's claim that `WebAgent-R1` is comparatively simple and self-sufficient.

## How The Paper Positions Itself Against Prior Web-Agent Training Methods

The paper compares several methods along four dimensions:

- whether the method learns through trial-and-error,
- whether it is on-policy,
- whether it is replay-buffer free,
- whether it is self-sufficient.

According to Table 1:

- Behavior Cloning: no trial-and-error, not on-policy, replay-buffer free, self-sufficient.
- AWR: no trial-and-error, not on-policy, not replay-buffer free, self-sufficient.
- DigiRL: yes trial-and-error, not on-policy, not replay-buffer free, self-sufficient.
- WebRL: yes trial-and-error, not on-policy, not replay-buffer free, not self-sufficient.
- `WebAgent-R1`: yes trial-and-error, yes on-policy, yes replay-buffer free, yes self-sufficient.

This table is central to the paper's framing. The authors present `WebAgent-R1` as the only method in this comparison that is:

- end-to-end,
- on-policy,
- replay-buffer free,
- free from external reward-model supervision.

## Experimental Setup

### Data

The paper uses:

- `9,460` public trajectories for behavior cloning,
- `165` human-verified tasks for evaluation,
- `647` remaining tasks for RL training.

Appendix A further states that the `9,460` trajectories come from `1,186` valid training samples collected with rule-based Playwright solvers.

### Evaluation Metric

The main metric is **task success rate (SR)**.

WebArena uses rule-based evaluation with three task types:

- String Match
- URL Match
- Program Execution

This matters because web tasks often do not have a single canonical trajectory; what matters is whether the final goal is achieved.

### Backbone Models

The paper uses:

- Qwen2.5-3B
- Llama3.1-8B

For prompting baselines, it also compares against:

- Qwen2.5-32B
- GPT-4o
- GPT-4o-Turbo
- QwQ-32B
- OpenAI-o3
- OpenAI-o4-mini

### Implementation Details

Reported implementation details:

- full-parameter fine-tuning on 1 node with `8 x NVIDIA A100 80GB`,
- DeepSpeed with ZeRO-3 offload,
- gradient checkpointing,
- FlashAttention2,
- bf16 mixed precision,
- SFT learning rate `5e-5`,
- SFT batch size `128`,
- cosine LR scheduler with `5%` warmup,
- RL learning rate `1e-6`,
- RL batch size `16`,
- KL coefficient `beta = 0.001`,
- clip ratio `epsilon = 0.2`,
- maximum context length `16,384`,
- maximum new tokens `1024`,
- vLLM for rollout,
- tensor parallel size `1`,
- GPU memory utilization ratio `0.7`,
- rollout sampling with temperature `1.0` and top-p `1.0`.

## Main Results

## 1. Prompting Baselines Still Struggle

Average success rates on WebArena-Lite for prompting:

| Model | Avg SR |
| --- | ---: |
| Qwen2.5-3B | 6.1 |
| Llama3.1-8B | 8.5 |
| Qwen2.5-32B | 16.9 |
| GPT-4o | 13.9 |
| GPT-4o-Turbo | 17.6 |
| QwQ-32B | 22.4 |
| OpenAI-o3 | 39.4 |
| OpenAI-o4-mini | 36.9 |

The paper's interpretation is that raw model size is not enough. Domain-specific web knowledge and web-specific training matter a lot.

## 2. Behavior Cloning Already Helps A Lot

Average success rates after behavior cloning:

| Model | Avg SR |
| --- | ---: |
| Qwen2.5-3B + BC | 20.0 |
| Llama3.1-8B + BC | 20.6 |

Important comparison emphasized by the paper:

- Qwen2.5-3B goes from `6.1` to `20.0` after BC.
- The BC-trained 3B model beats `GPT-4o` (`13.9`).

## 3. RL On Top Of BC Gives Another Big Jump

Average success rates after `WebAgent-R1`:

| Model | Avg SR |
| --- | ---: |
| Qwen2.5-3B + WebAgent-R1 | 33.9 |
| Llama3.1-8B + WebAgent-R1 | 44.8 |

Key improvements highlighted by the paper:

- Qwen2.5-3B: `6.1 -> 20.0 -> 33.9`
- Llama3.1-8B: `8.5 -> 20.6 -> 44.8`

## 4. Comparison Against Other Finetuning Methods

For `Llama3.1-8B`, average success rate comparison:

| Method           | Avg SR |
| ---------------- | -----: |
| Behavior Cloning |   20.6 |
| Filtered BC      |   23.0 |
| AWR              |   28.5 |
| DigiRL           |   30.3 |
| WebRL            |   42.4 |
| WebAgent-R1      |   44.8 |

So on this benchmark, `WebAgent-R1` is the best reported method in Table 2.

## Per-Domain Results Worth Remembering

For `Qwen2.5-3B`, `WebAgent-R1` achieves:

- Reddit: `26.3`
- GitLab: `53.3`
- CMS: `48.6`
- Map: `26.9`
- Shopping: `24.4`
- Average: `33.9`

For `Llama3.1-8B`, `WebAgent-R1` achieves:

- Reddit: `47.4`
- GitLab: `56.7`
- CMS: `57.1`
- Map: `23.1`
- Shopping: `44.4`
- Average: `44.8`

One interesting pattern in Table 2 is that the `Llama3.1-8B` `WebAgent-R1` model is especially strong on GitLab, CMS, and Shopping, but weaker on Map than some competing methods.

## Training Dynamics

The paper analyzes three signals during RL:

- reward,
- trajectory length,
- number of interactions.

It describes a three-phase training pattern:

### Phase 1: Initial Skill Acquisition

- reward rises quickly,
- trajectory length increases sharply,
- number of interactions increases.

Interpretation from the paper:

- the agent is rapidly learning basic skills,
- it becomes more proactive,
- it starts succeeding on easier tasks.

### Phase 2: Exploration For Policy Refinement

- reward growth plateaus and fluctuates slightly,
- trajectory length stabilizes,
- number of interactions drops.

Interpretation from the paper:

- the agent is exploring multiple strategies,
- it is refining the policy,
- it is becoming more interaction-efficient.

### Phase 3: Final Policy Stabilization

- reward improves again,
- trajectory length increases modestly,
- interaction count stabilizes.

Interpretation from the paper:

- the model is exploiting what it has learned,
- behavior becomes more stable and consistent.

The paper also notes that Qwen2.5-3B and Llama3.1-8B show similar learning patterns, which the authors take as evidence that the framework scales across model sizes.

## Ablation Study

The paper studies two variants with Qwen2.5-3B:

- `WebAgent-R1-ZERO`: start RL directly from an off-the-shelf model, with no behavior cloning.
- `WebAgent-R1-CoT`: start from a long-CoT SFT model.

## Ablation 1: Behavior Cloning Is Crucial

`WebAgent-R1-ZERO`:

- starts at `6.1` success rate,
- drops to `4.8` after RL.

The paper's explanation is that without BC, the model:

- lacks web-specific knowledge,
- often generates incomplete or malformed actions,
- rarely gets positive rewards,
- therefore cannot explore effectively.

This is one of the clearest conclusions in the paper: **RL alone is not enough to bootstrap a capable web agent from an off-the-shelf base model.**

## Ablation 2: Long-CoT Behavior Cloning Helps, But RL Gains Are Smaller

Long-CoT BC leads to a stronger SFT starting point:

- standard SFT: `20.0`
- long-CoT SFT: `24.5`

After RL:

- `WebAgent-R1`: `33.9`
- `WebAgent-R1-CoT`: `30.3`

So:

- long-CoT improves the BC model,
- but RL adds less on top of the long-CoT initialization.

The paper's hypothesis is that deterministic reasoning patterns learned during long-CoT BC may narrow exploration during RL, reducing the chance of discovering new strategies.

## Thinking Format Analysis

The paper compares prompting with and without the thinking format.

### Results From Table 3

| Method | Avg SR | Response Length | # Interactions |
| --- | ---: | ---: | ---: |
| Qwen2.5-3B, no thinking format | 3.2 | 139 | 6 |
| Qwen2.5-3B, with thinking format | 6.1 | 142 | 17 |
| Llama3.1-8B, no thinking format | 4.8 | 43 | 7 |
| Llama3.1-8B, with thinking format | 8.5 | 39 | 11 |
| o4-mini, no thinking format | 15.9 | 56 | 5 |
| o4-mini, with thinking format | 36.9 | 57 | 10 |

The paper's key interpretation is very important:

- the gain does **not** mainly come from much longer single-turn responses,
- the gain comes from **more interaction rounds**.

This is one of the paper's most interesting ideas: thinking prompts appear to make the agent interact more deeply with the environment rather than simply "think longer" within a single turn.

## Test-Time Scaling Through More Interactions

Building on the above result, the paper varies the maximum number of interaction turns and finds that allowing more interactions consistently improves success rate for:

- prompting,
- SFT,
- RL.

The authors describe this as a new form of **test-time scaling for web tasks**:

- not longer single-turn generations,
- but deeper multi-turn interaction with the environment.

Their hypothesis is that more turns enable:

- deeper exploration,
- longer trajectories,
- iterative refinement of actions,
- more informed decisions.

## Out-Of-Distribution Generalization

The paper also evaluates on five domains from the `WebVoyager` benchmark using `Qwen2.5-3B`.

| Domain | Prompting | SFT | WebAgent-R1 |
| --- | ---: | ---: | ---: |
| Allrecipes | 0% | 4% | 28% |
| Amazon | 4% | 4% | 24% |
| Arxiv | 20% | 20% | 24% |
| Coursera | 16% | 16% | 44% |
| Google Map | 4% | 16% | 40% |
| Average | 8.8% | 12% | 32% |

The paper uses this to argue that the method generalizes beyond the WebArena domains seen during training.

## Prompting And Output Format

The system prompt defines the agent as a web browsing assistant that receives simplified HTML and emits python-style pseudo-code actions.

Important prompt constraints from Appendix D:

- output exactly one action per round,
- separate reasoning and action into `<think>` and `<answer>` tags,
- do not act on elements not present in the observation,
- use `# Element` to describe the chosen element,
- use `Wait` if the page may still be loading,
- never use the browser's address bar,
- for actions like Click, Type, Search, Select Dropdown Option, and Hover, `element` must not be `None`.

This prompt design matters because the paper later shows that including the thinking format improves results substantially.

## Long-CoT Data Augmentation

To create long-CoT behavior-cloning data, the paper augments the original BC dataset using a strong reasoning model, `QwQ-32B`.

The augmentation prompt provides:

- the user's intent,
- the action history,
- the current HTML observation,
- the next action,
- optional remarks.

The reasoning model is asked to explain the agent's decision-making process in **first-person narrative**, as if deciding in real time.

This produces a long-CoT SFT model, which is then used to initialize the `WebAgent-R1-CoT` variant.

## Examples From The Paper

These examples are especially useful for learning how the agent behaves in practice.

### Example 1: CMS Best-Seller Query

Task: "What are the top-3 best-selling products in Jan 2023?"

Trajectory shown in Figure 6:

1. Click `REPORTS`
2. Click `Bestsellers`
3. Type `01/01/2023`
4. Type `01/31/2023`
5. Select period `Month`
6. Click the report action
7. Scroll down
8. Exit with: `Impulse Duffle, Overnight Duffle, and Hawkeye Yoga Short-32-Blue`

What this example teaches:

- the task requires multiple structured operations,
- the agent must navigate reports rather than answer directly,
- successful behavior depends on choosing the right report view, date range, and period granularity.

### Example 2: Map Driving-Time Query

Task: "From my stay at Homewood Suites Southpointe, what's the estimated driving time to reach PPG Paints Arena?"

Trajectory shown in Figure 7:

1. Click the route/planning element
2. Type `Homewood Suites Southpointe`
3. Type `PPG Paints Arena`
4. Click to confirm/compute
5. Exit with `34 minutes`

This example shows a short but goal-directed information retrieval task.

### Example 3: Shopping Sort Task

Task: "List products from living room furniture category by descending price"

Trajectory shown in Figure 8:

1. Hover one menu
2. Hover another menu
3. Click the category
4. Select dropdown option `Price`
5. Click to apply descending sort
6. Exit with confirmation that the category is listed by descending price

This example shows that not all tasks are simple click-type-exit flows; hover actions and ordering operations matter.

### Example 4: GitLab Token Retrieval

Task: "Get me my RSS feed token"

Trajectory shown in Figure 9:

1. Click
2. Click
3. Click
4. Scroll down
5. Click
6. Exit with the RSS token

This example shows a navigation-heavy task where the answer is hidden inside account settings.

### Example 5: Reddit Post Edit

Task: "Edit my post on Star Trek Starfleet Academy series by adding a line to the body that says 'Every watch makes me feel like a kid again'"

Trajectory shown in Figure 10:

1. Search for the post
2. Click the post
3. Type the new sentence into the post body
4. Scroll down
5. Click to save
6. Exit with confirmation that the line was added

This example shows a state-changing task that is verified through final webpage state rather than pure text output.

## Short Comparison: Standard R1 vs Long-CoT R1

Table 5 compares outputs on the same CMS best-seller task.

`WebAgent-R1` writes short reasoning such as:

- identify the `REPORTS` element,
- click it,
- identify `Bestsellers`,
- click it.

`WebAgent-R1-CoT` writes much more detailed reasoning:

- restates the user's goal,
- inspects current page structure,
- explains why `Reports` is the right route,
- rules out distractors,
- justifies the next click.

The paper uses this to show that long-CoT augmentation really does change the reasoning style, not just the final score.

## Limitations And Potential Risks

The paper explicitly states several limitations:

- it uses only textual input, not screenshots or other visual input,
- it depends on rule-based outcome rewards,
- such rewards may not be available in more open-ended interactive tasks,
- the action space is fixed and predefined,
- this limits flexibility when new or unseen operations are needed.

The paper also highlights deployment risk:

- if such agents are used in real production systems, especially with administrative privileges, they may accidentally take destructive actions,
- in CMS-like environments this could include modifying or deleting sensitive data.

Suggested future safeguards mentioned by the paper:

- permission controls,
- verification prompts,
- safeguards for high-impact or irreversible actions.

## The Most Important Learnings To Remember

1. `WebAgent-R1` is not just "RL for web agents"; it is specifically **end-to-end, on-policy, multi-turn RL** with real environment interaction.
2. The paper's strongest practical conclusion is that **behavior cloning is necessary before RL**.
3. Dynamic context compression is a key systems contribution because web observations are too large to keep in full across long trajectories.
4. Parallel browser rollout is the mechanism that makes grouped multi-turn RL feasible.
5. Binary task-success rewards are enough to produce strong gains in this setting.
6. Thinking prompts help, but the paper argues they help mainly by increasing the **number of interactions**, not by greatly increasing per-turn verbosity.
7. This leads to one of the paper's most interesting conceptual claims: **test-time scaling for web agents can come from deeper multi-turn interaction**.
8. Long-CoT behavior cloning improves the starting policy, but may reduce RL exploration gains later.
9. The method generalizes beyond the training benchmark, at least on the reported WebVoyager OOD evaluation.

## Final Takeaway

My condensed reading of the paper is:

`WebAgent-R1` shows that capable web agents can be trained effectively by combining a supervised warm start with simple on-policy end-to-end RL in real web environments, as long as the system solves two practical problems well: keeping long interaction histories manageable and collecting trajectories efficiently.

The two ideas I would remember most are:

- **warm-start first, then RL**, and
- **for web agents, more interaction depth can be a form of test-time scaling.**
