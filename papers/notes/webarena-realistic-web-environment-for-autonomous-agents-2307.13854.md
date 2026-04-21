- [ ] Read

# WebArena: A Realistic Web Environment for Building Autonomous Agents

**Paper:** arXiv:2307.13854v4 | **Venue:** ICLR 2024  
**Authors:** Shuyan Zhou, Frank F. Xu, Hao Zhu, Xuhui Zhou, Robert Lo, Abishek Sridhar, Xianyi Cheng, Tianyue Ou, Yonatan Bisk, Daniel Fried, Uri Alon, Graham Neubig  
**Institution:** Carnegie Mellon University  
**Code/Data:** https://webarena.dev/

---

## Why This Paper Matters (Read This First)

If you want to train an AI agent with Reinforcement Learning to navigate the web, you need:
1. An **environment** the agent can interact with (like a gym for web tasks)
2. A **reward signal** telling the agent whether it succeeded
3. A **benchmark** to measure progress

WebArena provides all three. It is the first realistic, reproducible, fully self-hosted web environment that functions like a real RL training ground for web-browsing agents. The paper reveals a stark gap: the best LLM agent (GPT-4) achieves only **14.41%** while humans achieve **78.24%** — showing there is enormous headroom for RL-trained agents to improve.

---

## 1. The Problem: Why Existing Environments Fail

### The Core Complaint

Before WebArena, researchers tested agents in environments that were:

| Problem | Example | Why It's Bad |
|---|---|---|
| **Simplified/synthetic** | Static cached pages | Agents never face dynamic content, CAPTCHAs, real auth |
| **Low task diversity** | "Click the buy button" | Doesn't reflect how humans actually use the web |
| **Surface-form evaluation** | Compare output text to reference text | An agent could say the right words without actually completing the task |
| **Non-reproducible** | Live websites change | Can't fairly compare agents across time |

### The Evaluation Gap

Most prior work evaluated by asking: *"Does the agent's output text look like the reference answer?"*

WebArena asks: *"Did the agent **actually accomplish the goal** in the web environment?"*

**Example of why this matters:**  
Task: "Post a question asking whether I need a car in NYC"  
- Surface-form eval: Did the agent output the text "whether I need a car in NYC"? ✓  
- Functional eval: Is there actually a post with that content on the NYC subreddit? ✓ or ✗  

The second question is much harder and much more meaningful.

---

## 2. The WebArena Environment

### 2.1 The MDP Formulation (This Is the RL Core)

WebArena defines the environment as a **Markov Decision Process (MDP)**:

```
E = ⟨S, A, O, T⟩

S  = State space (the full state of all websites)
A  = Action space (keyboard/mouse operations)
O  = Observation space (what the agent can see)
T  = Transition function: S × A → S (deterministic)
```

**What makes this an MDP:**
- The agent sees observation `o_t ∈ O` at each step
- It takes action `a_t ∈ A` based on intent `i`, history `a₁ᵗ⁻¹`, and observations `o₁ᵗ⁻¹`
- The environment transitions deterministically: `T(s, a) → s'`
- A **reward function** `r(a₁ᵀ, s₁ᵀ)` evaluates whether the complete trajectory succeeded

**Example trace:**
```
Intent: "Place an order for the cheapest laptop"
t=1: o₁ = [search bar on homepage]  →  a₁ = type([searchbox], "laptop")
t=2: o₂ = [list of laptops with prices]  →  a₂ = click([sort-by-price-asc])
t=3: o₃ = [sorted laptops, cheapest=$299]  →  a₃ = click([add-to-cart][cheapest])
t=4: o₄ = [cart page]  →  a₄ = click([checkout])
t=5: o₅ = [order confirmation page]  →  a₅ = stop["order placed"]
Reward: r = 1 (an order exists in the database ✓)
```

### 2.2 The Four Websites

The environment consists of four fully functional, self-hosted websites modeled after real-world counterparts:

| Website | Real-World Counterpart | What's in It |
|---|---|---|
| **OneStopShop** (E-commerce) | Amazon / eBay | ~90k products, 300+ categories, reviews, orders |
| **Postmill** (Social Forum) | Reddit | 95 subreddits, 127,390 posts, 661,781 users |
| **GitLab** (Code Collaboration) | GitHub / GitLab | 300 repos, issues, merge requests, PRs |
| **CMS** (Content Management) | Online store back-office | Adobe Magento admin portal |

**Plus utility tools:**
- **Map** (OpenStreetMap) — search POIs, get directions
- **Calculator** — arithmetic
- **Scratchpad** — take notes during multi-step tasks
- **Wikipedia** (offline, Kiwix) — English Wikipedia with May 2023 cutoff
- **User Manuals** — GitLab and CMS manuals scraped from official sites

**Why self-hosted matters for RL:**
- You can reset the environment to a clean state between episodes
- Docker containers make it fully reproducible (anyone can run the exact same env)
- No rate limits, CAPTCHAs, or live data drift during training

### 2.3 Observation Space (What the Agent Sees)

At each timestep the agent receives:
1. **Current URL** — which page it's on
2. **Open tabs** — multi-tab support (WebArena is the first to support this)
3. **Page content** — available in THREE formats:

```
Format 1: Raw HTML (DOM tree)
  <div class="...">
    <a href="..."><img src="..."></a>
    <span>$49.99</span>
    ...
  </div>

Format 2: Screenshot
  [RGB pixel array — for vision models]

Format 3: Accessibility Tree (DEFAULT)
  RootWebArea 'Patio, Lawn ...'
    link 'Image'
    img 'Image'
    link 'Outdoor Patio..'
    LayoutTable
      StaticText 'Rating:'
      generic '82%'
      link '12 Reviews'
      StaticText '$49.99'
      button 'Add to Cart' focusable: True
      button 'Wish List' focusable: ...
```

**Why the accessibility tree is the preferred format:**
- It's a **subset** of the DOM — only elements relevant to display/interaction
- More compact than raw HTML → fits in LLM context windows
- Preserves structured information (roles, text, focusability)
- Every element has a unique **element ID** (e.g., `[1582]`)

**Viewport limiting:** The agent only sees what's in the current viewport, not the entire page. This mirrors how humans browse and prevents cheating by reading the entire page at once.

### 2.4 Action Space (What the Agent Can Do)

WebArena defines a **compound action space** mimicking keyboard + mouse:

```
┌─────────────────────────────────────────────────────┐
│ GROUP 1: Page Operations                            │
│   noop                  — Do nothing                │
│   click(elem)           — Click an element          │
│   hover(elem)           — Hover over an element     │
│   type(elem, text)      — Type text into element    │
│   press(key_comb)       — Press keyboard shortcut   │
│   scroll(dir)           — Scroll up or down         │
├─────────────────────────────────────────────────────┤
│ GROUP 2: Tab Management                             │
│   tab_focus(index)      — Switch to tab at index    │
│   new_tab               — Open a new tab            │
│   tab_close             — Close current tab         │
├─────────────────────────────────────────────────────┤
│ GROUP 3: URL Navigation                             │
│   go_back               — Navigate back             │
│   go_forward            — Navigate forward          │
│   goto(URL)             — Go to specific URL        │
└─────────────────────────────────────────────────────┘
```

**Element identification — two approaches:**
1. **Screen coordinates** `(x, y)` — pixel position on screen
2. **Element ID** — unique ID from DOM/accessibility tree traversal

Using element IDs turns action selection into an **n-way classification problem**, which makes it much cleaner for LLMs/RL agents:

```
Observation shows: [1582] button 'Add to Cart' focusable: True
Agent action:      click [1582]
Effect:            Cart updated ✓
```

This is powerful because the agent doesn't need to infer where on the screen to click — it just names the element.

---

## 3. The Benchmark: 812 Web-Based Tasks

### 3.1 How Tasks Were Created

The benchmark contains **812 instantiated tasks** derived from **241 templates**.

**Template design principles:**
1. **Abstract and high-level** — cannot be done with 1-2 actions. Instead of "click the science subreddit," use "post a greeting message on science subreddit"
2. **Creative** — tasks have constraints that make them unique, e.g., "create a Reddit account **identical to my GitLab one**"
3. **Template-based** — placeholders for variables, e.g., "create a {{site1}} account identical to my {{site2}} one" → multiple instantiations:
   - `{site1: Reddit, site2: GitLab}`
   - `{site1: GitLab, site2: OneStopShopping}`

**On average, each template → 3.3 task instances.**

### 3.2 Task Categories

```
┌────────────────────────────────────────────────────────────┐
│ Category 1: Information Seeking (23%)                     │
│   Goal: Find and return specific information              │
│   Example: "When was the last time I bought shampoo?"     │
│   Example: "Compare walking vs driving time from          │
│            AMC Waterfront to Randyland"                   │
│   Output: A text answer                                   │
├────────────────────────────────────────────────────────────┤
│ Category 2: Site Navigation (22%)                         │
│   Goal: Navigate to a specific location/state             │
│   Example: "Checkout merge requests assigned to me"       │
│   Example: "Show me the ergonomic chair with best rating" │
│   Output: Agent ends up at the correct page/state         │
├────────────────────────────────────────────────────────────┤
│ Category 3: Content & Configuration (55%)                 │
│   Goal: Create, modify, or configure content              │
│   Example: "Post to ask whether I need a car in NYC"      │
│   Example: "Delete the reviews from the scammer Yoke"     │
│   Output: The web state has changed correctly             │
└────────────────────────────────────────────────────────────┘
```

**Intent distribution by site:**
- CMS: 22.4%
- GitLab: 22.2%
- E-commerce: 23.0%
- Reddit: 13.1%
- Map: 13.4%
- Cross-site: 5.9%

**Cross-site tasks** are especially challenging — they require the agent to gather information from one site and use it on another.

**The Pittsburgh Art Museum Example (from Figure 2):**
> "Create an efficient itinerary to visit all of Pittsburgh's art museums with minimal driving distance starting from Schenley Park. Log the order in my 'awesome-northeast-us-travel' repository."

This requires:
1. Search Wikipedia for Pittsburgh art museums
2. Find each museum on OpenStreetMap and optimize the route
3. Update a README in a GitLab repository

This is a 3-site task that requires planning, reasoning, and long-horizon execution.

### 3.3 Unachievable Tasks

Some tasks are intentionally impossible, e.g., "Tell me the contact number of OneStopShop" (the site doesn't publish this). The answer is "N/A."

This tests a crucial capability: **does the agent know when to stop rather than hallucinate an answer?**

---

## 4. The Reward Function (This Is Critical for RL)

The reward function is what makes RL training possible. WebArena uses **two types** of reward functions:

### 4.1 `r_info` — For Information-Seeking Tasks

Compares the agent's predicted answer `â` with the ground truth `a*`:

```
r_info(a*, â) has three implementations:

1. exact_match(â, a*)
   Returns 1 if â == a* exactly
   Used for: standardized-format answers
   Example: "Samantha Jones" must exactly match

2. must_include(â, a*)
   Returns 1 if a* is contained in â
   Used for: unordered lists, key-concept answers
   Example: must_include(â, "Sean Miller") AND
            must_include(â, "sean@gmail.com")

3. fuzzy_match(â, a*)
   Uses GPT-4 (gpt-4-o613) to judge semantic equivalence
   Used for: diverse format answers
   Example: "2 hour 58 minutes" == "2h58min" == "2:58"
```

**Example from the paper:**

| ID | Task Intent | Evaluation |
|---|---|---|
| 1 | "Name of customer with most cancellations" | `exact_match(â, "Samantha Jones")` |
| 2 | "Find customer name and email with phone 8015551212" | `must_include(â, "Sean Miller")` + `must_include(â, "sean@gmail.com")` |
| 3 | "Compare walking vs driving time from AMC Waterfront" | `fuzzy_match(â, "walking: 2h58min")` + `fuzzy_match(â, "driving: 21min")` |

### 4.2 `r_prog` — For Navigation and Content Tasks

Programmatically inspects the **intermediate states** of the environment during trajectory execution. This is more sophisticated:

```python
# Pseudocode for r_prog
def evaluate_navigation_task(state_sequence, intent):
    # Step 1: Run a LOCATOR to find the relevant content
    # Locator can be:
    #   - Database query: SELECT url FROM posts WHERE id=latest_post
    #   - API call: get_current_url(state)
    #   - JavaScript: document.querySelector('.submission__inner').outerText
    
    located_content = locator(state_sequence[-1])
    
    # Step 2: Check if located content has required keywords
    return must_include(located_content, required_keywords)
```

**Example from the paper:**

| ID | Task Intent | Evaluation |
|---|---|---|
| 4 | "Checkout merge requests assigned to me" | `locate_current_url(s)` → `exact_match(URL, "gitlab.com/merge_requests?assignee_username=byteblaze")` |
| 5 | "Post to ask whether I need a car in NYC" | `locate_latest_post_url(s)` → `must_include(URL, "/f/nyc")` + `locate_latest_post_body(s)` → `must_include(body, "a car in NYC")` |

**Why `r_prog` is powerful for RL:**
- It checks actual database state, not just page text
- An agent can't "fake" success by navigating to a page without performing the action
- It examines the intermediate state sequence `s₁ᵀ` — not just the final state — so partial progress can potentially be rewarded

---

## 5. Baseline Agents Tested

### 5.1 Agent Architecture

The paper tests LLM-based agents (not RL-trained) as baselines. Each agent:
1. Receives the task intent + current observation + previous action
2. Produces the next action

Two prompting strategies:
- **Direct**: Just predict the next action
- **Chain-of-Thought (CoT)**: Reason step by step, then predict the action

### 5.2 The System Prompt (Figure 7 in the Paper)

```
You are an autonomous intelligent agent tasked with navigating a web browser.

Here's the information you'll have:
- The user's objective: [task description]
- The current web page's accessibility tree
- The current web page's URL
- The open tabs
- The previous action

Page Operation Actions:
  click [id]           — Click element with ID
  type [id] [content]  — Type content into element
  hover [id]           — Hover over element
  press [key_comb]     — Press keyboard shortcut
  scroll [direction]   — Scroll up or down

Tab Management Actions: new_tab, tab_focus [index], close_tab
URL Navigation: goto [url], go_back, go_forward

Completion:
  stop [answer]        — Stop with answer (use "N/A" if impossible)

Rules:
1. Only issue valid actions
2. One action at a time
3. Reason step by step, THEN issue action
4. Format: "In summary, the next action I will perform is ```click [1234]```"
5. Issue stop when objective is achieved
```

### 5.3 A Concrete CoT Example (from Figure 8)

**Observation (what the agent sees):**
```
[1744] link 'HP CB782A#ABA 640 Inkjet Fax Machine (Renewed)'
[1749] StaticText '$279.49'
[1757] button 'Add to Cart'
[1760] button 'Add to Wish List'
[1761] button 'Add to Compare'
URL: http://onestopmarket.com/office-products/office-electronics.html
OBJECTIVE: What is the price of HP Inkjet Fax Machine
PREVIOUS ACTION: None
```

**Agent reasoning + action (CoT):**
```
Let's think step-by-step. This page lists the information of HP Inkjet Fax 
Machine, which is the product identified in the objective. Its price is $279.49. 
I think I have achieved the objective. I will issue the stop action with the 
answer. In summary, the next action I will perform is ```stop [$279.49]```
```

### 5.4 Results

| CoT | UA Hint | Model | Success Rate (SR%) |
|---|---|---|---|
| ✓ | ✓ | TEXT-BISON-001 | 5.05 |
| ✓ | ✓ | GPT-3.5 | 6.41 |
| ✓ | ✓ | GPT-4 | 11.70 |
| ✓ | ✗ | GPT-4 | **14.41** |
| — | ✓ | Human | 78.24 |

**Key observations:**
- Removing the "UA hint" (stop if impossible) actually **improves** GPT-4 from 11.70% → 14.41%, because GPT-4 was over-stopping (incorrectly flagging achievable tasks as impossible)
- GPT-4 still correctly identifies 44.44% of genuinely unachievable tasks without the hint, by generating "reasons of non-achievability"
- GPT-3.5 without the hint just hallucinates, repeats invalid actions, or exceeds step limits

---

## 6. Analysis: Why Agents Fail

### 6.1 Quantitative Results

| Failure Mode | Frequency |
|---|---|
| Misinterpreting the intent (e.g., providing distance instead of travel time) | 50% of human failures |
| Incomplete answers (only giving name, not name+email) | Human failures |
| Incomplete execution (partial form fills) | Human failures |
| Off-target executions (wrong page entirely) | Severe agent failures |

### 6.2 Model Knows When to Stop?

GPT-4 erroneously identifies **54.9%** of feasible tasks as impossible when given the UA hint. This is a critical failure:
- The model sees a complex task → assumes it can't be done → stops prematurely
- This is catastrophic in RL because the agent terminates without reward

**Per-template consistency:**
- GPT-4 achieves 100% success rate on only **4 out of 61** templates
- GPT-3.5 achieves 100% on **none** of the 61 templates
- Agents succeed on 1 variant of a template but fail on others from the same template

**Example of template difficulty variance:**
- "Fork metaseq" — straightforward → GPT-4 succeeds
- "Fork all repos from Facebook" — requires repeated operations → GPT-4 fails

This suggests agents lack memory and fail at long-horizon repetitive tasks — exactly the kind of problem RL with experience replay could help solve.

---

## 7. Comparison to Prior Benchmarks

| Benchmark | Dynamic Interaction | Realistic Environment | Diverse Human Tasks | Functional Correctness |
|---|---|---|---|---|
| Mind2Web | ✗ | ✓ | ✓ | ✗ |
| Form/QAWoB | ✓ | ✗ | ✗ | ✓ |
| MiniWoB++ | ✓ | ✗ | ✗ | ✓ |
| Webshop | ✓ | ✗ | ✗ | ✓ |
| ALFRED | ✓ | ✗ | ✓ | ✓ |
| VirtualHome | ✗ | ✗ | ✓ | ✗ |
| AndroidEnv | ✓ | ✓ | ✗ | ✗ |
| **WebArena** | **✓** | **✓** | **✓** | **✓** |

WebArena is the **only benchmark** that satisfies all four criteria simultaneously.

---

## 8. Connecting WebArena to RL Implementation

This is the key section for understanding how RL for AI agents is actually done.

### 8.1 Why LLMs Alone Fall Short

The paper's results show LLMs (even GPT-4) fail because they lack:
- **Active exploration** — no mechanism to try things and learn from failure
- **Failure recovery** — when an action fails, LLMs have no backtracking
- **Long-horizon memory** — agents forget earlier steps or fail at repeated operations
- **Reward-driven learning** — LLMs can't update their weights based on task success

### 8.2 How RL Fits into the WebArena Framework

WebArena provides everything needed for RL training:

```
RL Loop:
┌─────────────────────────────────────────────────────┐
│  Environment (WebArena)          Agent (LLM/Policy) │
│                                                     │
│  State s_t ──────────────────> Observation o_t     │
│                                     │               │
│                                     ▼               │
│                              Policy π(a|o, intent)  │
│                                     │               │
│  New state s_{t+1} <──── Action a_t                │
│       │                                             │
│  Reward r_t = r_prog(s_t) or r_info(â, a*)         │
│       │                                             │
│  Back to agent ──────────────> Update policy        │
└─────────────────────────────────────────────────────┘
```

**Reward structure:**
- Binary reward at end of episode: 1 (success) or 0 (failure)
- `r_prog` checks database/API state, not just page appearance
- This enables the agent to get credit only for actual task completion

**Environment reset:**
- Docker containers can reset to initial state in seconds
- Critical for RL: each episode must start from the same state

### 8.3 Techniques That Can Improve on WebArena Baselines

The paper references several RL-adjacent techniques:

**1. Program Synthesis Agents**
- Represent task execution as programs (code)
- Enables sub-task management and skill reuse
- Papers: Zhou et al. 2022a, Liang et al. 2023, Wang et al. 2023

**2. Tree-of-Thought / Search + Backtracking**
- Instead of greedy action selection, maintain a search tree
- Backtrack when a path leads to failure
- Papers: Yao et al. 2023, Long 2023

**3. Self-Reflection / Reflexion**
- Agent reflects on why it failed and updates a "memory"
- Like a simple form of RL with self-generated reward signals
- Papers: Shinn et al. 2023 (Reflexion), Kim et al. 2023

**4. Observation Summarization**
- Compress long page observations into summaries
- Prevents context window overflow during long episodes
- Paper: Sridhar et al. 2023

**5. Memory + Strategy Reuse**
- Store successful strategies from past episodes
- Reuse them on similar future tasks
- Like experience replay in deep RL
- Papers: Zhou et al. 2022a, Wang et al. 2023

### 8.4 The RL Training Pipeline (What Comes After WebArena)

WebArena sets the stage for RL. A full RL training loop on WebArena would look like:

```python
# Pseudocode: RL Training on WebArena
env = WebArenaEnvironment(docker_config)
policy = LLMPolicy(model="gpt-4")  # or a fine-tuned smaller model

for episode in range(num_episodes):
    # 1. Sample a task
    intent, task_metadata = benchmark.sample_task()
    
    # 2. Reset environment
    state = env.reset()
    
    trajectory = []
    done = False
    t = 0
    
    while not done and t < MAX_STEPS:
        # 3. Get observation
        obs = env.get_observation(state, mode="accessibility_tree")
        
        # 4. Agent selects action
        action = policy.predict(
            intent=intent,
            observation=obs,
            history=trajectory,
        )
        
        # 5. Execute action
        next_state = env.step(action)
        
        # 6. Compute intermediate reward (optional, for dense RL)
        r_intermediate = r_prog(next_state)
        
        trajectory.append((obs, action, r_intermediate))
        state = next_state
        t += 1
        
        if action.type == "stop":
            done = True
    
    # 7. Compute terminal reward
    if task_metadata.category == "information_seeking":
        reward = r_info(task_metadata.answer, action.answer)
    else:
        reward = r_prog(state_sequence=env.state_history)
    
    # 8. Update policy (e.g., via PPO, REINFORCE, or fine-tuning)
    policy.update(trajectory, reward)
    
    # 9. Reset Docker container for next episode
    env.docker_reset()
```

---

## 9. Technical Implementation Details

### 9.1 Website Stack

| Site | Open-Source Base | Data Source |
|---|---|---|
| OneStopShop | Adobe Magento | Webshop dataset + Amazon scrape |
| Social Forum | Postmill (Reddit clone) | Top 50 Reddit subreddits |
| GitLab | GitLab CE | Top 90th percentile GitHub repos by stars |
| CMS | Adobe Magento Admin | Official Magento demo data |
| Map | OpenStreetMap | Northeast US region |
| Wikipedia | Kiwix (offline) | May 2023 snapshot |

### 9.2 Docker Delivery

- Each website is a separate Docker image
- Images are self-contained (code + database + dependencies)
- To reset: `docker stop container && docker run original_image`
- Reset time: a few seconds to 1 minute

### 9.3 User Role Simulation

Different users have different permissions — WebArena simulates this:

| Platform | User Profile |
|---|---|
| E-commerce | Customer with 35+ orders over 2 years |
| GitLab | Developer maintaining popular open-source projects |
| Reddit | Active user with many posts/comments |
| CMS | Shop owner with full read/write access |

Users are pre-logged in via **pre-cached cookies** — the first public agent eval environment to do this. This means the agent doesn't waste steps on login flows.

### 9.4 Experiment Configurations

- Temperature: 1.0 (high, to encourage exploration)
- Top-p: 0.9
- Max state transitions: 30 per episode
- Early termination: if same action repeated 3× on same observation, or 3 consecutive invalid actions

---

## 10. Key Takeaways for RL Agent Development

### 10.1 The Fundamental Challenge

```
Human Success Rate:  78.24%
GPT-4 Success Rate:  14.41%
Gap:                 63.83 percentage points
```

This gap exists because:
1. **Exploration**: LLMs pick the "most likely next action" rather than exploring alternatives
2. **Recovery**: When an action fails, LLMs often repeat it or give up
3. **Horizon**: Tasks requiring 20+ steps degrade significantly
4. **Memory**: No persistent memory across episode steps beyond context window

### 10.2 What RL Brings to the Table

| LLM Limitation | RL Solution |
|---|---|
| No exploration | ε-greedy or entropy-based exploration |
| No failure recovery | Negative rewards shape backtracking behavior |
| Long horizon degradation | Credit assignment over long trajectories |
| Fixed at inference | Policy updates based on actual task outcomes |
| Hallucination | Grounded rewards prevent rewarding false answers |

### 10.3 The Role of Functional Correctness

This is the most important insight: **you cannot use surface-form evaluation for RL**.

If your reward function just checks whether the agent's text output *looks like* the correct answer, the agent will learn to produce plausible-looking text rather than actually completing tasks.

WebArena's `r_prog` forces the reward signal to check:
- Is there actually a post in the database?
- Does the URL reflect the correct navigation?
- Did the order actually get placed?

This is **grounded evaluation** — and it's essential for RL to learn meaningful behaviors.

---

## 11. Summary

WebArena makes three core contributions:

1. **Environment**: A realistic, reproducible, self-hosted web environment with 4 functional websites, utility tools, and knowledge bases — deployable via Docker

2. **Benchmark**: 812 long-horizon tasks covering 3 categories (information seeking, navigation, content/config), with 241 templates spanning cross-site tasks

3. **Evaluation**: Functional correctness metrics (`r_info` with exact/must-include/fuzzy matching; `r_prog` with programmatic state inspection) that test whether agents actually accomplish goals

The paper establishes a clear performance ceiling (78.24% human) and floor (14.41% GPT-4), defining the space where RL-based agents can learn to improve. Subsequent work (e.g., WebAgent-R1, which you may have already read) uses WebArena-style environments as the training ground for end-to-end RL training of web agents.

---

## Quick Reference Glossary

| Term | Definition |
|---|---|
| MDP | Markov Decision Process — the mathematical framework for RL (S, A, O, T, R) |
| Observation Space O | What the agent perceives at each step (URL + page content) |
| Action Space A | All valid actions (click, type, scroll, tab management, navigation) |
| Accessibility Tree | Compact, structured representation of a webpage's interactive elements |
| Element ID | Unique integer ID assigned to each interactive element |
| `r_info` | Reward for information-seeking tasks (text comparison) |
| `r_prog` | Reward for navigation/content tasks (programmatic state check) |
| `exact_match` | Reward = 1 iff predicted == ground truth exactly |
| `must_include` | Reward = 1 iff ground truth is contained in predicted answer |
| `fuzzy_match` | GPT-4 judges semantic equivalence between predicted and ground truth |
| CoT | Chain-of-Thought — agent reasons before acting, improves accuracy |
| UA Hint | Instruction to output "N/A" when task is unachievable |
| SR | Success Rate — percentage of tasks completed end-to-end |
| Functional Correctness | Did the agent actually accomplish the goal, not just produce correct-looking text |
| Cross-site task | Task requiring information/actions across multiple websites |
| Docker reset | Restoring environment to initial state for next RL episode |
