- [ ] Read

# WorkArena: How Capable are Web Agents at Solving Common Knowledge Work Tasks?

**Paper:** arXiv:2403.07718v5 | ICML 2024  
**Authors:** Alexandre Drouin, Maxime Gasse, Massimo Caccia, Issam H. Laradji, Manuel Del Verme, Tom Marty, Léo Boisvert, Megh Thakkar, Quentin Cappart, David Vazquez, Nicolas Chapados, Alexandre Lacoste (ServiceNow Research + Mila + McGill + Université de Montréal)

---

## 1. The Big Picture — Why This Paper Exists

### The Problem

Knowledge workers (IT staff, HR, admin, white-collar) spend enormous time on repetitive digital tasks:
- Filtering lists
- Filling out forms
- Looking up information in knowledge bases
- Ordering from service catalogs
- Reading dashboards

These tasks are done through **Graphical User Interfaces (GUIs)** — primarily web browsers. The existing approach to automating them via **APIs** has limitations:
- APIs lack transparency (users can't see what's happening)
- APIs aren't universally available
- Users can't easily supervise or correct API-based automation

**UI-based assistants** solve this: the agent operates directly on the UI, just like a human would. The user can watch, intervene, and take back control at any moment.

### What Was Missing

Previous web agent benchmarks (MiniWoB, WebArena, WebShop) were either:
- Too simple (toy websites, synthetic tasks)
- Not representative of real enterprise workflows

**No one had tested web agents on the kind of software millions of workers use every day.**

### What This Paper Contributes

1. **WorkArena** — a benchmark of 33 tasks and 19,912 unique instances on the real ServiceNow enterprise platform
2. **BrowserGym** — a Python framework (built on OpenAI Gym) for building and evaluating web agents
3. **Empirical study** — comprehensive evaluation of GPT-4o, GPT-3.5, and Llama3 as zero-shot web agents

---

## 2. Background: What is ServiceNow?

ServiceNow is a cloud-based enterprise platform used by 7,000+ companies (85% of Fortune 500) for:
- IT service management
- HR workflows
- Customer service
- Security operations

It potentially impacts **12 million individuals** directly (employees of those companies), and far more including Disney+'s 500,000 daily customer help center users.

This makes it an ideal real-world test environment. The platform is accessible via a free **Personal Developer Instance** (cloud instance each researcher can spin up).

---

## 3. WorkArena Benchmark — Deep Dive

### Overview

| Stat | Value |
|------|-------|
| Total tasks | 33 |
| Total unique instances | 19,912 |
| Platform | ServiceNow (cloud) |
| Task type | Enterprise knowledge work |
| Evaluation | Automated (validation + oracle functions) |

### 3.1 How Tasks Are Defined

Each task has:
- A **natural language goal** provided to the agent (e.g., *"Create a new user with first name 'John', last name 'Smith', email 'john.smith@workarena.com'"*)
- Goals are generated from **human-designed templates** filled with pre-defined values (so tasks are unambiguous and explicit)
- A **validation function** — checks if the task was completed correctly (real-time feedback)
- An **oracle function** — a hard-coded Playwright script that completes the task perfectly (serves as ground truth and benchmark maintainability tool)

### 3.2 The Six Task Categories

#### A. Lists (12 tasks, 6,900 instances)

Two sub-types:

**Filtering tasks (6 tasks):**
- Build a complex filter on a list (1–5 conditions)
- Example: *"Create a filter for the 'incident' list to extract all entries where Priority is '1-Critical' AND Category is 'Hardware'"*
- UI is non-trivial: must expose a hidden menu, add conditions one by one, fill dropdowns, hit "Run"
- Validation: client-side check that the resulting list satisfies all conditions

**Sorting tasks (6 tasks):**
- Sort a list by up to 3 columns
- Example: *"Sort the incidents list by Priority (ascending), then Created (descending)"*
- Requires opening a hidden sort menu, adding sort levels
- Validation: client-side check on the resulting order

Each type has 6 variants (one per data table: users, incidents, hardware assets, change requests, asset list, service catalog items)

**Why these are the hardest:** List tasks require interacting with a non-standard HTML widget that LLMs have never seen. All LLMs achieve 0% success rate on list-filter tasks.

#### B. Forms (5 tasks, 5,000 instances)

- Create a new entry in a data table (users, incidents, hardware assets, change requests, problems)
- Fields range from 1 to 26 per form
- Complexity sources:
  - Some fields are hidden behind tabs
  - Some fields use **dynamic auto-completion** (type text, select from dropdown that appears)
  - Some fields use **date pickers** (calendar widgets)
  - Some fields conditionally appear based on other fields (e.g., "Resolution notes" only appears when Status = "Resolved")
- Validation: database query to check the created entry has all correct values

**Example (Figure 3 in paper):**
Task: *"Create a new hardware asset with Model category='Computer', Model='Lenovo ThinkStation S20', Vendor='Lenovo', Installed='2024-01-01', Serial number='SN-456-789'"*

The UI has many fields, auto-completion boxes, tabs to navigate, and a date picker — all of which must be handled correctly.

#### C. Knowledge Bases (1 task, 1,000 instances)

- Search the platform's knowledge base to answer a specific question
- Flow: search with keywords → browse results → find the article → extract the answer → report it in chat
- Example: *"What is the password for conference room A-651?"*

**How knowledge base is constructed:**
- 100 facts (item + value pairs, e.g., "Password to conference room A-561 → roo918k")
- GPT-4 generates HTML articles that contain each fact
- GPT-4 generates 10 alternative phrasings of each question
- GPT-3.5 validates that questions are answerable from the article
- Validation accepts slight wording variations (e.g., "8.5/10", "85%", "8.5 out of 10" all count as correct for a satisfaction rating)

#### D. Service Catalogs (9 tasks, 3,550 instances)

- Navigate a product catalog and order items with specific configurations
- Example: *"Order a new iPad Pro with configuration {'colour': 'space grey', 'storage': '128 Gb'}"*
- Complexity varies by number of configurable options
- Validation: database query verifying the order request has the correct specifications

#### E. Dashboards (4 tasks, 1,862 instances)

- Extract numerical data from charts on a dashboard
- Example: *"What is the value of 'Hewlett-Packard' in the 'Configuration Item by Manufacturer' chart (in percent)?"*
- Requires: locating the right chart among multiple charts, finding the right label, reading the value
- Complexity increases when multiple charts are present or min/max reasoning is required
- Validation: check if agent's text response contains the correct key/label/value

#### F. Menus (2 tasks, 1,600 instances)

Two sub-types:

**AllMenu task (1,000 instances):**
- Navigate ServiceNow's "All" menu to reach a specific module
- Example: *"Navigate to the 'Open' module of the 'Problem' application"*
- Flow: open "All" menu → search for module → select correct one
- Tricky: many applications share module names like "Open" — must pick the right one

**Impersonation task (600 instances):**
- Log into the platform as a different user (IT support scenario: diagnose an issue as that user)
- Validation: verify the expected user is now logged in

---

### 3.3 Why WorkArena is Hard: The "Wild Web of Work"

Three technical challenges make ServiceNow especially difficult:

#### Challenge 1: Non-Standard, Dynamic UIs

ServiceNow doesn't follow standard web development conventions:
- Forms conditionally show/hide fields based on other field values
- Right-clicking opens dynamic context menus in certain areas
- UI behavior is application-defined, not browser-standard

Agents trained on typical websites will encounter surprising behavior.

#### Challenge 2: Non-Standard, Exotic HTML

ServiceNow uses:
- Nested `<iFrames>` within pages
- **Shadow DOMs** (HTML trees hidden inside components, inaccessible by normal DOM traversal)
- Proprietary JavaScript APIs
- Custom HTML tags that don't conform to W3C standards

This requires strong **out-of-distribution generalization** — the agent must understand page structure it has never seen in training.

#### Challenge 3: Prohibitively Large HTML / DOM

The Document Object Model (DOM) of ServiceNow pages is enormous:
- Flat HTML text: **40k–500k tokens** even after basic cleaning (removing scripts, styles, empty elements)
- This overflows the context window of most LLMs (GPT-4o has 128K context; GPT-3.5 has 16K)

This is why the paper uses the **AXTree (Accessibility Tree)** instead of raw HTML — it's a more compact representation of interactive elements.

---

## 4. BrowserGym — The Agent Environment Framework

BrowserGym is the technical infrastructure that makes WorkArena (and other benchmarks) runnable. It's the equivalent of OpenAI Gym for web agents.

### 4.1 Architecture

```
BrowserGym uses:
  - Chromium browser (via Chrome DevTools Protocol / CDP)
  - Playwright Python library (browser automation)
  - OpenAI Gym interface (for RL compatibility)
```

The agent interacts in a **loop**:
```
Observation → Agent decides action → BrowserGym executes action in browser → New observation
```

This follows a **Partially Observable Markov Decision Process (POMDP)**:
- **State**: The full state of the browser/website (partially observable)
- **Observation**: What the agent can see at time t (subset of state)
- **Action**: What the agent does (click, type, navigate, etc.)
- **Reward**: Provided by the validation function (0 or 1 for task completion)

### 4.2 The Observation Space

At each step, the agent receives a multi-modal observation containing:

| Component | Description | Why Useful |
|-----------|-------------|------------|
| **Chat messages** | Full conversation history with user | Task goal + context |
| **Current page HTML** | Raw HTML (optional, very large) | Raw structure |
| **AXTree** | Accessibility tree (compact tree of UI elements) | Structured, compact, LLM-readable |
| **Screenshot** | Visual rendering of the page | For vision models |
| **Open tabs** | List of currently open URLs | Multi-page awareness |
| **Last error** | Stack trace from previous action if it failed | Error recovery |

**Augmented attributes** added to every element in AXTree/HTML:
- `bid` (Browser ID) — a unique identifier for every element on the page
- `left, top, right, bottom` — bounding box coordinates
- `visible` — whether the element is visible
- `clickable` — whether the element is clickable

**Example AXTree entry:**
```
[bid=123] button "Submit" [visible=True, clickable=True, left=450, top=300, right=550, bottom=330]
```

This lets agents both understand structure and click precisely without ambiguity.

### 4.3 The Action Space

BrowserGym has a rich, customizable action space organized into categories:

#### bid-based actions (refer to elements by their unique ID):
```python
click(bid)                    # Click element with this ID
fill(bid, text)               # Type text into input field
dblclick(bid, button)         # Double-click element
hover(bid)                    # Hover mouse over element
press(bid, key_comb)          # Focus element and press key combo
focus(bid)                    # Focus an element
clear(bid)                    # Clear an input field
select_option(bid, options)   # Select dropdown option(s)
drag_and_drop(from_bid, to_bid)
```

#### coord-based actions (refer to elements by pixel coordinates):
```python
mouse_move(x, y)
mouse_click(x, y, button)
mouse_dblclick(x, y, button)
mouse_drag_and_drop(from_x, from_y, to_x, to_y)
keyboard_type(text)
keyboard_press(key_comb)
```

#### Navigation:
```python
go_back()
go_forward()
goto(url)
```

#### Tab management:
```python
new_tab()
tab_close()
tab_focus(index)
```

#### Communication:
```python
send_msg_to_user(text)   # Send message in chat (for answer-retrieval tasks)
noop()                   # Do nothing (wait)
```

#### Python (advanced):
```python
# Any Playwright Python code — maximum flexibility
# UNSAFE — can run arbitrary browser automation
```

**Key design choices:**
- `action_set=bid` restricts to bid-based actions (recommended for most tasks)
- `multi_action=True` allows multiple actions per step (e.g., `click(12) click(52)`)
- `long_description` flag adds verbose descriptions of each action to the prompt
- `individual_examples` flag adds example calls to the prompt

### 4.4 Implementing a New Task in BrowserGym

To add a new task, implement 4 Python functions:

```python
def setup():
    """
    Runs before the episode starts.
    - Create any needed database entries
    - Navigate to starting URL
    - Authenticate the user
    - Set up initial state
    """
    pass

def teardown():
    """
    Runs after the episode ends.
    - Clean up any resources created during the episode
    - (e.g., delete test users, restore state)
    """
    pass

def validate() -> (reward: float, done: bool, message: str, info: dict):
    """
    Runs at each step to check if goal is achieved.
    - Query database to verify expected state
    - Check URL, page content, chat messages
    - Returns reward (0 or 1) and whether task is done
    """
    pass

def cheat():
    """
    OPTIONAL oracle function.
    - Hard-coded Playwright script that solves the task perfectly
    - Used to: verify task feasibility, generate training data,
      act as ground truth for reward signal
    """
    pass
```

**Three purposes of the oracle (cheat function):**
1. **Feasibility verification** — proves the task is solvable
2. **Ground truth for learning agents** — can generate expert demonstrations for imitation learning or RLHF
3. **Benchmark maintenance** — when ServiceNow updates its UI, oracle actions break first, alerting maintainers to update

### 4.5 Chat-Based Interaction

BrowserGym uniquely supports **chat-based interaction** between user and agent:
- The task goal is sent as the initial user message
- The agent can respond at any time via `send_msg_to_user(text)`
- Supports follow-up instructions that change over time (simulates real assistant use)
- Allows both **information retrieval** (agent asks question, returns answer) and **task execution** (agent performs actions)

---

## 5. The Agent Design

The paper implements a simple but effective **LLM web agent** as a baseline.

### 5.1 Chain-of-Thought (CoT) Prompting

The agent uses **chain-of-thought prompting** (Wei et al., 2022):
- At each step, the LLM is asked to first reason ("think") about what to do
- Then produce an action

```
Prompt → [Think: "I need to click the filter icon first, then add conditions..."]
       → [Action: click(bid=45)]
```

**Why CoT matters (from ablation):** Removing chain-of-thought drops performance by ~10 points on WorkArena for Llama3. This is one of the most impactful findings.

### 5.2 Observation Space Configuration

Controlled by flags:

| Flag | Effect |
|------|--------|
| `use_focused_element` | Include info about currently focused element |
| `use_last_error` | Include error from previous action |
| `coords=center` | Add center coordinates to each element |
| `coords=box` | Add full bounding box coordinates |
| `extract_visible_tag` | Tag elements by visibility |
| `extract_clickable_tag` | Tag elements by clickability |
| `filter_visible_only` | Only show currently visible elements |

### 5.3 History / Memory

LLMs don't naturally remember previous steps. Three mechanisms to address this:

**1. Action History (`use_action_history`):**
- Include all previous actions in the current prompt
- Gives the model a "memory" of what it has done
- *Most impactful history feature for GPT-4o on WorkArena*

**2. Error History (`use_error_history`):**
- Include all previous error messages in the prompt
- Helps recovery from mistakes

**3. Think History (`use_think_history`):**
- Re-inject previous chain-of-thought outputs into the current prompt
- Creates "artificial memory" — model can recall its own prior reasoning
- *Most useful for tasks requiring navigation across pages* (find info on page A, use it on page B)
- **Warning:** Can hurt performance by anchoring the model to early (possibly wrong) decisions, reducing self-correction

### 5.4 Zero-Shot Generalization

The agent is given a **single generic example** of the output format (not task-specific few-shot examples). This is by design:
- Goal is to develop agents that generalize to **new tasks** without task-specific examples
- Contrast with Kim et al. (2023) which used task-specific few-shot examples

### 5.5 Parse and Retry Loop

After the LLM produces a response, there's a **parsing loop** that:
- Validates the output format (is the action syntactically valid?)
- If invalid, re-prompts the LLM up to **4 times** with a "you made a parsing mistake" message
- This is mainly useful for weaker models (GPT-3.5) that sometimes produce malformed outputs

### 5.6 Prompt Truncation

Context windows are limited:
- GPT-4o: 40K token prompt limit (128K context total)
- GPT-3.5: 15K token prompt limit (16K context total)
- Llama3: 8K token prompt limit (8K context total)

When prompt exceeds limit: **progressively truncate HTML and AXTree from the end** until it fits.

This is a major bottleneck — WorkArena's large pages often exceed even GPT-4o's limits.

### 5.7 Max Steps Per Episode

Each episode allows a **maximum of 15 steps**. After 15 steps without completion, episode ends with failure.

Note: 15 steps is sufficient for MiniWoB, but some WorkArena tasks may legitimately require more (the oracle functions reveal the true minimum steps).

---

## 6. Experimental Results

### 6.1 Models Tested

| Model | Type | Context | Notes |
|-------|------|---------|-------|
| **GPT-4o** (gpt-4o-2024-05-13) | Closed-source | 128K | Best performer |
| **GPT-4o-V** | Closed-source + Vision | 128K | GPT-4o + Set-of-Mark screenshot |
| **GPT-3.5** (gpt-3.5-turbo-1106) | Closed-source | 16K | Weaker baseline |
| **Llama3-70B** (meta-llama-3-70B-instruct) | Open-source | 8K | Deployed on 4×A100 GPUs via TGI |

Best agent configuration found for each model via random search on MiniWoB (Table 1 in paper):
- GPT-4o: `use_thinking=True`, `use_action_history=True`, `extract_visible_tag=True`, `action_set=bid`, `individual_examples=True`, `long_description=True`
- GPT-3.5: Similar but with `use_focused_element=True`
- Llama3: `use_thinking=True`, `use_think_history=True`, `action_set=bid`

### 6.2 Main Results (Table 2)

**WorkArena Overall Success Rate:**

| Model | Overall SR | Dashboard | Form | Knowledge | List-filter | List-sort | Menu | Service Catalog |
|-------|-----------|-----------|------|-----------|-------------|-----------|------|-----------------|
| GPT-4o | **42.7%** | 62.5% | 40.0% | 80.0% | **0.0%** | 77.8% | 60.0% | 77.8% |
| GPT-4o-V | 41.8% | 72.5% | 34.0% | 70.0% | 0.0% | 65.6% | 90.0% | 65.6% |
| GPT-3.5 | 6.1% | 20.0% | 2.0% | 0.0% | 0.0% | 8.3% | 5.0% | 53.6% |
| Llama3 | 17.9% | 37.5% | 32.0% | 30.0% | 0.0% | 1.7% | 0.0% | 26.7% |

**For comparison:**
- MiniWoB: GPT-4o scores 66.1%, Llama3 scores 62.6%
- WebArena: GPT-4o scores 23.5%

### 6.3 Key Findings

#### Finding 1: GPT-4o Dominates

GPT-4o outperforms all other models on all benchmarks. The gap is **much larger on WorkArena** than on MiniWoB. This confirms WorkArena tests for capabilities that only emerge in the strongest LLMs — consistent with the literature on emergent abilities.

#### Finding 2: WorkArena is Genuinely Hard

Even GPT-4o only scores 42.7%. The difficulty comes from:
- Complex, non-standard UIs (enterprise software)
- Long observations that exceed context windows
- Multi-step tasks requiring precise navigation

**List-filter tasks achieve 0% for ALL models.** No model can reliably operate the non-standard HTML widget used for filtering.

#### Finding 3: Massive Open vs. Closed-Source Gap

Llama3-70B achieves 17.9% on WorkArena vs. GPT-4o's 42.7%. Preliminary experiments with smaller open-source models showed **flat 0%** on both WebArena and WorkArena. WorkArena is therefore a useful benchmark for tracking open-source LLM progress.

#### Finding 4: Vision Doesn't Help Much (Yet)

GPT-4o-V (vision-augmented, with Set-of-Mark screenshot) performs similarly to GPT-4o text-only (41.8% vs. 42.7%). Very minor improvements. This is attributed to lack of screen-related training data in current vision-language models.

#### Finding 5: 2D Coordinates Help on MiniWoB But Not WorkArena

Adding coordinate-based actions (`coords=box, action_set=bid+coord`) helps GPT-4o on MiniWoB (which has SVG-based tasks requiring precise clicking) but doesn't translate to WorkArena. This suggests **most web interactions don't actually require pixel-precise clicking** — bid-based element identification is sufficient and simpler.

---

## 7. Ablation Study — What Really Matters

The paper systematically toggles each feature to measure its individual impact.

### 7.1 Chain-of-Thought is Crucial

Removing `use_thinking` (chain-of-thought) causes the largest single performance drop:
- GPT-3.5: **41.3% → 30.2%** on MiniWoB (-11 points)
- Llama3: **59.8% → 48.6%** on MiniWoB (-11 points)

**Conclusion:** All three models rely heavily on chain-of-thought. It is non-negotiable for web agents.

### 7.2 More Features ≠ Better Performance

Adding more features to the prompt makes it longer. For GPT-3.5 and Llama3 (smaller context windows), this leads to **truncation**, which actually hurts performance. Examples:
- `long_description` (verbose action descriptions): **helps GPT-4o, hurts GPT-3.5/Llama3**
- `individual_examples` (example action calls): similarly context-dependent

**Lesson:** Prompt design must be tuned per model capacity. Feature engineering is not universal.

### 7.3 Memory Can Hurt

`use_think_history` (injecting previous thoughts into current prompt):
- Can help on tasks requiring cross-page navigation
- **Hurts on most WorkArena tasks** because it anchors the model to early decisions
- Models with think history are less likely to self-correct after mistakes

**Lesson:** Memory in LLM agents is a double-edged sword. More memory ≠ better performance.

### 7.4 Action History Helps GPT-4o

`use_action_history` (history of all previous actions):
- Clearly beneficial for GPT-4o (+several points on WorkArena)
- Less impactful for smaller models (context space is too precious)

---

## 8. The POMDP Framework for AI Agents

This section explains the underlying RL-relevant formalism used in the paper.

### 8.1 What is a POMDP?

**POMDP = Partially Observable Markov Decision Process**

The environment is modeled as:
- **S** = full state space (the entire website + browser state)
- **O** = observation space (what the agent can see at each step)
- **A** = action space (what the agent can do)
- **T** = transition function (how the environment changes after an action)
- **R** = reward function (signal telling the agent how well it's doing)
- **γ** = discount factor

The agent can never fully observe S — it only sees O (the current page's AXTree/screenshot/chat). This is why it's *partially observable*.

### 8.2 Why This Matters for RL

The POMDP formulation means WorkArena/BrowserGym can be used for **reinforcement learning training**, not just LLM evaluation:

```
Episode:
  t=0:  Agent receives observation o₀ (initial page + task goal in chat)
  t=0:  Agent takes action a₀ (e.g., click filter icon)
  t=1:  Environment transitions, agent receives o₁ (updated page)
        Validation function checks → reward r₁ (0 = not done, 1 = success)
  ...
  t=T:  Agent takes action aT
        Validation function → reward rT = 1 (task complete!) or 0 (max steps reached)
```

The **validation function provides the reward signal**. The **oracle function provides expert trajectories** that can be used for:
- Imitation learning (behavioral cloning)
- Reward shaping
- Demonstration-augmented RL (e.g., RLHF, DAgger)

### 8.3 Reward Structure

WorkArena uses **sparse binary rewards**:
- `r = 0` for every intermediate step
- `r = 1` when the validation function confirms task completion
- Episode ends at `r = 1` (task done) or after 15 steps (timeout = `r = 0`)

This is intentionally challenging for RL because:
- No intermediate reward signal to guide learning
- Agent must complete the full task correctly to get any reward
- This mirrors real-world scenarios where you only "know" a task is done when it's fully done

### 8.4 The Oracle as Expert Policy

The `cheat()` function is the **expert policy** π*:
```python
# Oracle for FilterIncidentList task (pseudocode):
def cheat():
    click(filter_icon_bid)        # Open filter menu
    click(add_condition_bid)      # Add first condition
    select_option(field_bid, "Priority")
    select_option(operator_bid, "is")
    select_option(value_bid, "1-Critical")
    click(add_condition_bid)      # Add second condition
    select_option(field_bid, "Category")
    select_option(operator_bid, "is")
    select_option(value_bid, "Hardware")
    click(run_button_bid)         # Apply filter
```

Oracle trajectories can generate **demonstration datasets** for:
- Supervised fine-tuning (SFT) of LLMs on web agent tasks
- Offline RL (train agent from logged demonstrations)
- Online RL with demonstration-guided exploration

---

## 9. BrowserGym as an RL Training Platform

### 9.1 Gym Interface

BrowserGym follows the standard **OpenAI Gym** interface:
```python
import gymnasium as gym

env = gym.make("browsergym/workarena.servicenow-filter-asset-list-v0")

obs, info = env.reset()  # Start new episode, get initial observation

while True:
    action = agent.decide(obs)           # Agent picks action
    obs, reward, terminated, truncated, info = env.step(action)
    
    if terminated or truncated:
        break
    # reward = 0 most steps, = 1 when task is complete
```

### 9.2 Observation Space in Practice

For a typical WorkArena task, the observation looks like:

```python
{
    "chat_messages": [
        {"role": "user", "content": "Create a filter for the incident list..."}
    ],
    "axtree_txt": """
        [bid=1] heading "Incidents"
        [bid=45] button "Filter" [visible=True, clickable=True]
        [bid=46] list "incident list"
          [bid=47] listitem "INC0000001 Priority:1-Critical Category:Hardware"
          [bid=48] listitem "INC0000002 Priority:5-Planning Category:Inquiry"
        ...
    """,
    "screenshot": <PIL Image>,
    "open_tabs": ["https://instance.service-now.com/incident_list.do"],
    "last_action_error": None,
    "focused_element_bid": None
}
```

### 9.3 Why This Enables RL Research

The three-pronged setup (validation + oracle + gym interface) enables multiple ML training approaches:

| Approach | How WorkArena Enables It |
|----------|--------------------------|
| **Zero-shot LLM evaluation** | Just prompt the LLM with the observation, parse output as action |
| **Few-shot prompting** | Oracle provides example trajectories for few-shot examples |
| **Imitation Learning (BC)** | Oracle trajectories → supervised training on (observation, action) pairs |
| **Online RL (PPO, A2C)** | Validation function as reward signal, Gym interface for rollouts |
| **Offline RL (IQL, CQL)** | Logged oracle trajectories as offline dataset |
| **RLHF / DPO** | Human-rated trajectories or oracle as preference signal |
| **RL from scratch** | 0/1 sparse reward, 15-step horizon |

---

## 10. Comparison with Other Benchmarks

### 10.1 Benchmark Landscape

| Benchmark | Type | Tasks | Real Sites | Enterprise | Key Challenge |
|-----------|------|-------|------------|------------|---------------|
| **MiniWoB** | Toy web | 125 | No | No | Simple clicks/types |
| **WebShop** | Simulated e-commerce | ~10k | No | No | Product search/ordering |
| **WebArena** | Realistic multi-domain | 190 | Yes (emulated) | No | Multi-step web navigation |
| **Mind2Web** | Real-world diverse | 2,000 | Yes | No | Generalization across sites |
| **WebLINX** | Real-world multi-turn | 2,337 | Yes | No | Dialogue + navigation |
| **WebVoyager** | Real consumer sites | 300 | Yes | No | Information retrieval |
| **WorkArena** | Enterprise software | 33 tasks / 19,912 instances | Yes (ServiceNow) | **Yes** | Complex UIs, long context |

### 10.2 Difficulty Spectrum

MiniWoB (easiest) → WebArena → WorkArena (hardest real-world enterprise tasks)

GPT-4o scores: MiniWoB 66% → WorkArena 43% → WebArena 24% (note: WebArena's lower score due to different task types, not strictly harder)

### 10.3 Why WorkArena's Zero% on List Tasks is Important

The 0% success rate on list-filter tasks reveals something crucial: **current LLMs have a hard ceiling when UI elements are non-standard**. This is not a reasoning failure — GPT-4o understands what it needs to do. It's an **interaction failure** — the LLM cannot reliably operate the unusual filter widget.

This suggests future work should focus on:
- Training on more diverse web UIs
- Better grounding of LLM outputs to novel UI elements
- Possibly fine-tuning on ServiceNow-specific interaction patterns

---

## 11. Societal Impact

### Positive Impacts

1. **Productivity**: Automating repetitive digital tasks frees workers for complex problem-solving
2. **Accessibility**: Visually-impaired users can direct an agent to perform UI interactions they cannot do themselves
3. **Labor market**: Expands talent pool by reducing barriers to roles requiring software proficiency

### Negative Impacts

1. **Labor displacement**: Automation of knowledge work tasks could eliminate roles
2. **Cybersecurity**: Human-like web agents could be weaponized for elaborate cyberattacks
3. **Privacy**: Enterprise LLM agents transmit sensitive information (HR data, IT credentials) to cloud APIs
4. **Energy**: Inference at scale has significant environmental cost

---

## 12. Key Takeaways for Learning RL for AI Agents

This paper is fundamentally about **evaluating** LLM agents, but its architecture directly informs how to **train** RL agents. Here's what you should absorb:

### 12.1 The Core Loop

Every web agent RL system works like this:
```
1. Define environment (BrowserGym task with setup/teardown/validate/cheat)
2. Define observation space (what the agent sees — AXTree, screenshot, history)
3. Define action space (what the agent can do — bid-based, coord-based)
4. Define reward signal (validate() returns 0 or 1)
5. Train agent (LLM + prompting, fine-tuned LLM, RL policy, etc.)
6. Evaluate on held-out instances
```

### 12.2 Sparse Rewards are the Standard (and the Challenge)

WorkArena uses binary sparse rewards (0 until task complete, then 1). This is realistic but makes RL training hard. Techniques to handle this:
- **Oracle demonstrations** to bootstrap learning (imitation before RL)
- **Reward shaping** (partial credit for sub-goals, e.g., "reward 0.5 if filter menu was opened")
- **Curriculum learning** (start with simpler tasks, gradually increase difficulty)

### 12.3 Chain-of-Thought = Built-in Policy Structure

The fact that chain-of-thought prompting is the single most important feature tells us:
- **The policy architecture matters** — agents need internal reasoning, not just reactive responses
- In RL terms: the "policy" for web agents should include a planning/thinking component
- This is the foundation of modern LLM agents like ReAct, Reflexion, etc.

### 12.4 Observation Design is Critical

The choice between HTML vs. AXTree vs. Screenshot is not trivial:
- Raw HTML: too large, overflows context
- AXTree: compact, structured, LLM-readable, **best for most tasks**
- Screenshot: useful for visual tasks but limited by vision model quality
- Combined: potentially best but expensive

In RL terms, this is **observation engineering** — a key part of the MDP design.

### 12.5 Action Space Design

`bid`-based actions (referring to elements by ID) outperform `coord`-based actions for most web tasks because:
- They don't require visual grounding
- They're robust to UI rendering differences
- They abstract away pixel-level details the policy shouldn't need to worry about

This is analogous to using **high-level actions** (e.g., move piece E2→E4) vs. **low-level actions** (individual motor commands) in robot learning — the right abstraction level massively affects learning difficulty.

### 12.6 The POMDP Formalism Matters

Web tasks are POMDPs, not MDPs. The agent:
- Cannot see the full database state
- Cannot see all UI elements at once (must scroll, navigate)
- Must maintain a "mental model" of state across steps

Architecturally, this means:
- **Memory mechanisms** are necessary (action history, think history)
- **Memory must be selective** — too much memory hurts by anchoring to old states
- **Recurrent or attention-based architectures** are natural fits

---

## 13. Implementation Tips (Practical)

### Setting Up WorkArena

```bash
# Install
pip install browsergym-workarena

# Set up ServiceNow Personal Developer Instance
# (Free at developer.servicenow.com)
export SNOW_INSTANCE_URL="https://your-instance.service-now.com"
export SNOW_INSTANCE_UNAME="admin"
export SNOW_INSTANCE_PWD="your-password"

# Install WorkArena on your instance
python -m workarena.install
```

### Running a Task

```python
import gymnasium as gym

env = gym.make("browsergym/workarena.servicenow-filter-asset-list-v0")
obs, info = env.reset()

# obs contains: chat_messages, axtree_txt, screenshot, open_tabs, last_action_error
print(obs["chat_messages"])  # [{"role": "user", "content": "Create a filter..."}]
print(obs["axtree_txt"])      # Compact accessibility tree of current page

# Agent picks action (e.g., an LLM parsing the AXTree to find the filter button)
action = 'click(bid="45")'

obs, reward, terminated, truncated, info = env.step(action)
# reward = 0 (not done), terminated = False
```

### Using the Oracle

```python
# Check if a task is solvable and what the optimal trajectory looks like
env = gym.make("browsergym/workarena.servicenow-filter-asset-list-v0")
obs, info = env.reset()

# Get oracle actions
oracle_actions = env.unwrapped.cheat()
# oracle_actions = [list of Playwright actions that solve the task]

# Execute oracle
for action in oracle_actions:
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated:
        print(f"Task solved! Reward: {reward}")
        break
```

---

## 14. Connections to Other Papers in Your Notes

| This Paper | Related To |
|-----------|------------|
| POMDP + sparse reward framework | DeepSeek-R1 (chain-of-thought via RL), WebAgent-R1 (RL for web agents) |
| BrowserGym Gym interface | Standard RL environments (OpenAI Gym) |
| Oracle demonstrations | Behavioral cloning / RLHF in LLMs |
| AXTree observation | Structured state representations in RL |
| Chain-of-thought prompting | DeepSeek-R1's GRPO training of reasoning |
| Zero-shot generalization goal | Autogenesis self-evolving agents |

**WebAgent-R1** (another paper in your notes) directly builds on the BrowserGym/WorkArena paradigm but adds **end-to-end RL training** using GRPO — taking the validation function as a reward signal to actually fine-tune the LLM policy, rather than just evaluating fixed LLMs.

---

## 15. Summary

WorkArena answers: *"How good are current LLMs at doing the web-based tasks that real knowledge workers do every day?"*

**Answer:** Not good enough yet. GPT-4o gets 42.7%, with specific failure modes:
- 0% on list-filter tasks (non-standard UI widget)
- Strong on knowledge retrieval (80%) and service catalog ordering (78%)
- Massive gap between open-source and closed-source models

**BrowserGym provides** a reusable, extensible platform where the same agent can be tested across MiniWoB (toy), WebArena (realistic web), and WorkArena (enterprise) in a single unified framework.

**For RL practitioners:** This paper establishes the benchmark, the environment API, the reward signal (validation functions), and the expert data source (oracle functions) — all the ingredients needed to train RL agents for web automation. The challenge now is: can RL training close the gap from 42.7% toward human-level (78%+)?
