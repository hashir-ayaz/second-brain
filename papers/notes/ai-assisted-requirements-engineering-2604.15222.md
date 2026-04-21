- [ ] Read

# AI-Assisted Requirements Engineering: What This Paper Actually Teaches

Source paper: [AI-Assisted Requirements Engineering: An Empirical Evaluation Relative to Expert Judgment](https://arxiv.org/pdf/2604.15222)

## Short Summary

This paper asks a practical question: can modern LLMs help systems engineers review requirements the way experienced humans do?

The answer is **yes, but only for part of the job**.

The paper shows that LLMs are useful for:
- catching structural and linguistic problems in requirements
- doing fast, consistent first-pass audits
- classifying requirements into functional vs non-functional categories

But the paper also shows that LLMs are still weak at:
- understanding deeper domain intent
- judging whether a requirement is truly necessary
- deciding whether it is actually feasible in the real project
- resolving trade-offs across the broader system context

So the main lesson is:

> AI should be used as a **requirements pre-audit copilot**, not as the final decision-maker.

---

## Main Important Bullet Points

- The best use of AI in requirements engineering is **decision support**, not replacement of experts.
- LLMs are strongest on **surface-form and structure-sensitive checks** such as ambiguity, compound wording, missing measurable targets, and implementation-biased phrasing.
- Human experts are still needed for **feasibility, necessity, conceptual completeness, and system-level trade-offs**.
- AI and humans may agree that a requirement is bad, but **disagree on why it is bad**.
- Model performance is **task-dependent**. One model may do better on binary classification, while another does better on nuanced non-functional categories.
- Prompt design matters. The paper suggests that even simple changes in framing affect classification quality.
- Human reviewers themselves are not perfectly consistent, so AI’s value is partly in **consistency and repeatability**.
- The paper supports a **human-in-the-loop workflow**:
  1. AI pre-audit
  2. human review and reconciliation
  3. expert validation

---

## What Problem The Paper Is Solving

Requirements engineering is one of the earliest and most important stages in building systems. If requirements are vague, incomplete, untestable, or solution-biased, those problems show up later as:
- design confusion
- bad verification plans
- rework
- cost overruns
- schedule slippage

The paper focuses on whether LLMs can help review requirements according to an INCOSE-style notion of a "good requirement."

The key question is not "can AI write text that looks like a requirement?"

The key question is:

> Can AI evaluate requirement quality in a way that is meaningfully aligned with experienced systems engineers?

That is a much more useful question for real engineering practice.

---

## The Core Framework: What Counts as a Good Requirement

The paper uses seven INCOSE-aligned criteria for automated assessment:

- **Essential**: the requirement expresses something the system truly needs
- **Independent**: it says what is needed, not how to implement it
- **Unambiguous**: it can be interpreted in one clear way
- **Complete**: it includes the necessary conditions, units, bounds, or details
- **Singular**: it expresses one idea rather than bundling multiple requirements together
- **Feasible**: it is realistically achievable under project constraints
- **Verifiable**: it can be tested, inspected, or analyzed

The paper deliberately excludes two other qualities from automation:
- **Correct**
- **Conforming**

That exclusion is important. The authors argue that current AI cannot reliably judge these because they depend heavily on domain truth and organization-specific rules.

This is one of the best insights in the paper: not every requirement-quality dimension is equally automatable.

---

## How The Study Was Designed

The paper combines two experiments.

### 1. Requirement Quality Evaluation

The first experiment uses a real-world-style engineering case called **Dr. Tools**, an RFID-based operating-room inventory management system.

This dataset includes:
- 31 stakeholder requirements
- 76 optimized system requirements

Three certified systems engineers reviewed the requirements and created a human baseline. Later, a broader survey was distributed to more than 300 systems engineers, with 21 complete and 2 partial responses. A set of 20 requirements was selected for survey comparison, especially around cases where model disagreement existed.

Participants had to:
- decide whether each requirement was acceptable or problematic
- identify which of the seven criteria were violated

The AI side used three models:
- Claude Sonnet 3.5
- GPT-4 / GPT-4o
- Llama 3

### 2. Functional vs Non-Functional Classification

The second experiment uses the **PROMISE** dataset:
- 969 software requirements total
- 444 functional requirements
- 525 non-functional requirements

The non-functional requirements were divided into subtypes such as:
- security
- usability
- operability
- performance
- availability
- maintainability
- scalability
- fault tolerance / reliability
- legal / compliance
- portability

The models had to:
- classify each requirement as Functional or Non-Functional
- assign a subtype when the requirement was non-functional

### Why This Method Matters

This is a smart design because the paper evaluates AI on two different but related jobs:
- **quality auditing**
- **requirement-type classification**

That makes the conclusions more practical than a paper that only tests one narrow benchmark.

---

## What The Paper Found

### 1. AI Can Be Surprisingly Good At First-Pass Quality Review

For the requirement-quality task, the standout result is that **Claude Sonnet 3.5 matched individual engineer judgments about 85% of the time** in the reported comparison.

By contrast:
- GPT-4o was reported around **45%**
- Llama 3 around **47.9%**

The paper’s deeper point is not just that one model won.

It is that:
- AI can identify many problematic requirements at near-expert levels in some settings
- the strongest gains happen on **structural and linguistic defects**
- consistency matters because human reviewers vary in strictness

The human survey itself showed large variation across engineers. Agreement that a requirement had quality issues ranged from about **10% to 84%** depending on the requirement, which means AI is entering a process where even experts are not perfectly uniform.

That matters because it reframes AI’s role:

> AI is not competing against a perfect gold standard. It is operating inside a noisy human judgment process.

### Common Problem Areas In The Requirements

The survey results suggest the most frequent issues were:
- **Complete** problems in about **66%** of the reviewed cases
- **Verifiable** problems in about **42%**
- **Independent** problems in about **32%**
- **Singular** problems in about **26%**

By comparison, **essentiality** and **feasibility** were less frequently flagged, but those are also the areas where human judgment matters the most.

That pattern fits intuition:
- AI can often detect bad wording
- AI struggles more with "should this requirement exist at all?" and "is this realistic?"

---

### 2. AI Can Classify Functional vs Non-Functional Requirements, But Each Model Has Biases

On the PROMISE dataset, the paper finds that LLMs can meaningfully distinguish between functional and non-functional requirements, but not in a uniform way.

Key findings:
- **GPT-4o** was reported as the best overall choice for the simple binary FR vs NFR classification task, at roughly **85% accuracy**, when given a clear single-label prompt.
- **Llama 3** had the highest recall on functional requirements at **86.3%**, especially when requirements used explicit "shall..." patterns.
- **Claude 3.5 Sonnet** was strongest on non-functional subcategories, with recall above **88%** and up to **91.7%** in some categories like maintainability.

This is a strong practical lesson:

> "Best model" depends on the exact subtask.

The paper also shows that each model had a classification bias. The reference distribution was about **45.8% Functional** and **54.2% Non-Functional**, but:
- Claude labeled about **70.6%** of items as Functional
- GPT-4o labeled about **37.4%** as Functional and **62.6%** as Non-Functional
- Llama labeled about **29.3%** as Functional and **70.7%** as Non-Functional

So even when models are useful, they are not neutral. They bring their own systematic tendencies.

For real workflows, that means you should not just ask "is the model accurate?"

You should also ask:
- what errors does it make repeatedly?
- what categories does it over-predict?
- where is it overconfident?

---

### 3. The Most Important Insight: Verdict Agreement Is Not The Same As Reasoning Agreement

This is probably the most valuable idea in the paper.

The authors found that AI and human experts may often agree that a requirement should be revised, but they do **not necessarily agree on the underlying reason**.

The paper characterizes the gap like this:
- AI focuses on formal rule violations
- humans focus on ambiguity, missing context, conceptual intent, and trade-off logic

This means AI can be right at the surface level while still being wrong in the way that matters most for engineering.

Example:
- AI says a requirement is bad because it is not singular
- human says it is bad because it hides an architectural assumption

Both may mark it as flawed, but the human explanation is more useful for designing the fix.

This is why the paper argues against full automation.

---

## What The Paper Ultimately Recommends

The paper proposes a three-step workflow:

1. **Initial AI Pre-Audit**
   AI scans draft requirements and catches linguistic and structural issues.

2. **Human Review and Reconciliation**
   Engineers inspect AI flags, accept the obvious ones, reject weak ones, and add missing context.

3. **Expert Validation**
   Experts focus on the hardest judgments such as necessity, feasibility, trade-offs, and architecture-level meaning.

This division of labor is sensible.

The paper’s table of responsibilities basically implies:

- AI is strong on:
  - unambiguous
  - singular
  - independent
  - basic completeness
  - basic verifiability

- Humans remain primary on:
  - essential
  - feasible
  - contextual completeness
  - real testability under project constraints

That is a useful operating model well beyond requirements engineering.

---

## My Reading Of The Real Lesson

The paper is really teaching a broader principle:

> LLMs are best used to standardize the **text-checkable layer** of engineering work, while humans remain responsible for the **truth-checkable layer**.

Text-checkable layer:
- wording quality
- structure
- category labels
- explicit omissions
- measurable phrasing

Truth-checkable layer:
- whether the requirement reflects the real problem
- whether it is technically achievable
- whether it creates downstream contradictions
- whether it matches stakeholder intent

That split is extremely useful for designing AI-assisted workflows.

---

## How This Applies To Your Simulation RL Environments

This paper is not directly about RL, but the transfer is very strong.

If you build simulation environments for training agents, then your environment specs, task definitions, reward descriptions, success metrics, evaluation scripts, and scenario docs are all basically a form of **requirements engineering**.

You can apply the paper almost directly.

## 1. Treat Every Environment Spec As A Requirements Document

For each environment, separate:

- **Functional requirements**
  - what the agent must be able to do
  - what actions, transitions, tools, or task completions are required

- **Non-functional requirements**
  - determinism or stochasticity constraints
  - latency limits
  - reset behavior
  - observability assumptions
  - safety constraints
  - realism / fidelity goals
  - evaluation robustness
  - sample-efficiency expectations

This alone will make your environments cleaner.

---

## 2. Use The Seven Criteria As A Lint Pass For RL Specs

### Essential

Ask:
- does this environment rule serve the benchmark goal?
- is this difficulty meaningful, or just noise?

In RL, many benchmark quirks are not essential. They just create accidental complexity.

### Independent

Ask:
- does the requirement define the task outcome, or does it prescribe the agent’s internals?

Bad example:
- "the agent must use memory and planning"

Better:
- "the task requires retaining information across 20 steps"

You want to specify **capability requirements**, not hard-code the solution method.

### Unambiguous

Ask:
- could two engineers implement different environments from this same sentence?

Terms like:
- quickly
- efficiently
- robustly
- near-optimal
- reasonable

should almost always be replaced with measurable thresholds.

### Complete

In RL this often means specifying:
- observation semantics
- action meanings
- reward units and scale
- termination conditions
- truncation conditions
- initial state distribution
- randomization ranges
- hidden variables
- seed behavior
- evaluation horizon

This is one of the highest-value takeaways from the paper.

### Singular

Split requirements like:
- reward logic
- success condition
- safety constraint
- curriculum logic
- reset policy

Do not bury multiple requirements in one sentence.

### Feasible

This is where human judgment remains crucial.

Ask:
- can an agent realistically learn this under the available horizon, reward density, compute budget, and exploration burden?
- is the environment harder than intended because of accidental design choices?

LLMs may help flag anomalies, but they should not be trusted as the final judge here.

### Verifiable

Every important environment requirement should map to:
- a unit test
- an integration test
- a measurable benchmark metric
- or a rollout-based evaluation protocol

If you cannot verify it, it is not yet a good benchmark requirement.

---

## 3. Use AI For Pre-Audit, Not Final Sign-Off

The paper’s workflow transfers almost perfectly to RL environment design:

1. Write the environment spec in natural language
2. Run an LLM audit against the seven criteria
3. Rewrite ambiguous or compound requirements
4. Have a human reviewer check feasibility, realism, benchmark validity, and reward-hacking risk
5. Convert the cleaned spec into tests and evaluation scripts

That gives you speed without giving up judgment.

---

## 4. Use AI To Find Loopholes

A very useful extension for RL:

Ask the model to generate:
- loophole policies that satisfy the literal wording but violate the intended behavior
- reward-hacking strategies
- hidden ambiguity cases
- conflicting interpretations of the same spec

This is basically the RL equivalent of the paper’s "rationale gap."

If the model can exploit your task definition through wording alone, your benchmark spec is probably under-specified.

---

## 5. Keep Humans Responsible For The Hard Stuff

Based on the paper, the human review layer in RL should stay responsible for:
- whether the task is scientifically useful
- whether the benchmark actually measures the intended capability
- whether the reward function matches the task objective
- whether the environment leaks shortcuts
- whether the task difficulty is feasible and calibrated
- whether multiple requirements contradict each other across docs and code

This is the RL version of the paper’s point that AI cannot reliably own "essential" and "feasible."

---

## Practical Workflow I Would Use For Your RL Environments

### Recommended Process

1. Write a one-page environment spec in plain English.
2. Split it into functional and non-functional requirements.
3. Run an LLM audit for the seven criteria.
4. Force every non-verifiable statement to become measurable.
5. Ask the model to propose loopholes and adversarial interpretations.
6. Do human review on feasibility, realism, and benchmark validity.
7. Link each final requirement to a test, metric, or evaluation artifact.

### Useful Traceability Chain

Try to keep this chain explicit:

`research goal -> environment requirement -> implementation detail -> test/eval -> failure mode`

That traceability mindset is very aligned with the paper.

---

## Prompt Template You Could Reuse

```text
Audit the following RL environment specification as if you are a requirements engineer.

Evaluate each requirement against these criteria:
Essential, Independent, Unambiguous, Complete, Singular, Feasible, Verifiable.

For each requirement:
1. mark pass/fail for each criterion
2. explain the most important issue
3. rewrite the requirement in a better form
4. propose at least one concrete test or metric
5. list any loopholes or reward-hacking interpretations

Then provide:
- the top 5 highest-risk ambiguities
- any hidden assumptions about observations, actions, reward, reset, or termination
- any parts that prescribe an agent architecture instead of a task capability
```

---

## Limitations And Cautions

The paper is useful, but I would not overgeneralize it.

Some limitations:
- the human survey used a relatively small final response set
- one part of the evaluation focused on a specific medical-system case
- the survey set was selected from disagreement cases, which is useful for stress-testing but not a perfectly broad sample
- model behavior is prompt-sensitive
- some results depend heavily on how the requirement is phrased
- the paper itself treats certain criteria as inherently not fully automatable

So the safest takeaway is not:

> "LLMs can now do requirements engineering."

The safer takeaway is:

> "LLMs are becoming very useful as structured requirement auditors, especially before human review."

---

## Final Takeaway

If I compress the whole paper into one practical lesson for you:

> Use LLMs to clean, structure, classify, and stress-test your environment specifications, but keep humans responsible for deciding what really matters, what is actually learnable, and what the benchmark is truly measuring.

That is the part I would directly carry into simulation RL work.
