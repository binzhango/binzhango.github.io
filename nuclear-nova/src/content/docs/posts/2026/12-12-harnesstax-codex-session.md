---
title: "How I use HarnessTax to tune Codex"
date: 2026-12-12
author: BZ
compactTables: true
description: "Codex reused 96.3% of my input tokens from cache. Five tool results still accounted for 29% of the estimated cost. Here’s what I’d change first and how I’d measure it."
categories:
  - AI ENGINEERING
tags:
  - codex
  - harnesstax
  - coding-agents
  - prompt-caching
---

[HarnessTax](https://github.com/HarnessTax/harnesstax) reads the logs my coding agent already keeps. It estimates how much each part of a request costs, including the pieces that Codex sends again on later calls.

On the third model call in one session, Codex read an 11,911-token result from a file inspection. By the time I checked the report, Codex had sent that result **77 times**. One inspection accounted for 917,147 input tokens across those requests.

On the calls HarnessTax could price, that one result cost an estimated **53¢** to read. All my prompts combined cost **11¢**.

<!-- more -->

## My assessment of the session

Prompt caching worked exceptionally well. The first request was already heavy, and the conversation grew to **5.4 times** its starting size without a single compaction. I’d focus on what Codex reads early and how long it carries that information forward.

| Metric | My session | How I read it |
| --- | ---: | --- |
| Estimated API cost | \$4.64 | Partial pricing |
| Main model calls | 79 | Compare with similar tasks |
| First request | 26,216 tokens | Heavy for a 33-token prompt |
| Last request | 140,453 tokens | Check what’s still useful |
| Compactions | 0 | Look for a natural break |
| Input from cache | 96.3% | Excellent reuse |
| Tool outputs | 54.3% of cost | First place to look |
| My prompts | 2.4% of cost | Little to gain by shortening them |
| Unused tool definitions | About 1.3% of cost | Low priority |

These are my judgments about one long session. HarnessTax doesn’t grade the numbers. My target for future coding tasks is **20–35% lower cost per successful task** with the same quality. I haven’t measured a saving yet.

## Get a report for one session

The software around a model is called its **harness**. It decides which tools to offer, runs them and puts their results into the next request. In the [HarnessTax paper](https://arxiv.org/pdf/2612.05657), Melissa Z. Pan and colleagues compared Claude Code, Codex and Pi. With the model held fixed, costs often differed even when the researchers couldn’t detect a difference in task success.

After reading the paper, I installed the [Codex plugin](https://github.com/HarnessTax/harnesstax#understand-the-session-you-are-in). These are the one-time setup commands.

```bash
codex plugin marketplace add HarnessTax/harnesstax
codex plugin add harnesstax@harnesstax
```

Once I restart Codex and [enable the plugin hooks](https://github.com/HarnessTax/harnesstax/blob/main/docs/guide.md#codex), I can type `ht` on its own in Codex CLI. The hook reads the current session locally without calling a model. I use `ht all` to compare sessions.

You can also open the dashboard directly from a terminal with [uv](https://docs.astral.sh/uv/guides/tools/), even without the plugin.

```bash
uvx harnesstax all --open
```

The dashboard opens with totals across sessions. To investigate one task, go to **Most expensive sessions**, select **Codex** and open a row. Sorting by date helps me find the task I just finished.

I kept the dashboard HTML private because it can contain commands and project paths. Both plots use the priced calls from the same session snapshot.

## Where the cost went

HarnessTax could price the first **75 of 79 main calls**. The last four had no listed rate. Two automatic reviewers made another 27 calls, also unpriced. That leaves 75 priced calls out of 106 overall.

The gap matters. Call 76 alone used **132,889 uncached input tokens**, almost as many as the first 75 calls combined. The \$4.64 figure estimates API cost for the priced calls only. It doesn’t tell me what I paid through my Codex subscription.

<figure class="diagram">
<p class="diagram__title">Where the estimated $4.64 went</p>
<div class="diagram__body">
<img class="diagram__wide" data-inline-svg src="/diagrams/harnesstax/session-cost.svg" alt="Tool outputs account for 54.3% of the priced session, followed by new model output at 15.2% and instructions at 11.3%. My prompts account for 2.4%." />
<img class="diagram__narrow" data-inline-svg src="/diagrams/harnesstax/session-cost.narrow.svg" alt="Tool outputs account for 54.3% of the priced session, followed by new model output at 15.2% and instructions at 11.3%. My prompts account for 2.4%." />
</div>
<figcaption>My session, split into individual cost categories using HarnessTax 0.1.4. Values are rounded independently. Less than a cent of input was absent from the log.</figcaption>
</figure>

The report gives me [several views of the same spending](https://github.com/HarnessTax/harnesstax/blob/main/docs/method.md#the-report). The \$2.52 for tool outputs is already inside the \$2.82 for **Accumulated context**. It also appears under **Tools**, where adding tool definitions and the calls Codex wrote brings the total to \$3.53. Adding those rows together would count the same results several times.

### Why cached input cost the most

I checked the token counters in the Codex session log. Across 79 main calls, Codex sent **7,596,922 input tokens**. That counts each appearance of a token. The last request alone contained 140,453.

| Usage | Tokens in 79 calls | Tokens in 75 priced calls | Cost of 75 calls |
| --- | ---: | ---: | ---: |
| Cached input | 7,315,328 | 6,888,192 | \$2.76 (59.3%) |
| Uncached input | 281,594 | 148,111 | \$1.18 (25.5%) |
| Generated output | 17,837 | 17,616 | \$0.70 (15.2%) |

The cache hit rate was **96.3%** across the 79 calls and **97.9%** on the 75 priced calls. Even at the discounted rate, nearly 6.9 million cached tokens made up **59.3% of the cost**.

Imagine a test log that Codex reads once and keeps sending. “Tool output” tells me where the text came from. “Cached input” tells me what a later read cost. The same text can be both. To cut that expense, I’d start with the size of the log.

## Limit what tools send back

In **Most expensive tool output**, I compare **Tokens** with **Times sent**. Here are my five most expensive results, with the commands replaced by general descriptions.

| Result | Tokens | Times sent | Cost |
| --- | ---: | ---: | ---: |
| Initial file inspection | 11,911 | 77 | \$0.53 |
| Checklist | 5,924 | 76 | \$0.26 |
| API listing | 5,316 | 69 | \$0.22 |
| Browser query A | 6,586 | 52 | \$0.18 |
| Browser query B | 6,020 | 50 | \$0.16 |
| Five results | 35,757 | — | \$1.34 |

Those five results accounted for **29% of the priced total**. I summed the costs before rounding to cents. Send counts include the four unpriced calls.

The checklist was shorter than either browser result, yet it cost more. It entered on call 4. The first browser result arrived on call 28. I’d narrow the early inspection commands first, since their results can stay in the conversation for dozens of calls.

When a test fails, I want the test name, exit status, failed assertion and path to the full log. If the assertion points into a parser, Codex can read that function and the failing input next. On a retry I want to know whether the failure changed.

I already use [RTK](https://github.com/rtk-ai/rtk) to filter shell output. It can shorten a listing, but Codex still decides whether to request five records or five thousand. `rtk gain` estimates how much output RTK removed. HarnessTax shows how much the remaining output cost over the rest of the session.

Here’s the first change I’d test in my [global `~/.codex/AGENTS.md`](https://developers.openai.com/codex/guides/agents-md).

```markdown
## Context efficiency

- Use RTK for shell commands where available.
- Search before reading a large file. Return matching lines
  with paths and line numbers, then read the relevant section.
- Aim for 1,000 tokens on the first exploratory read.
  Expand it when a decision needs more evidence.
- Filter JSON, API responses and listings before returning them.
  Avoid bundling several large results into one reply.
- Save full logs to disk before filtering. On each poll,
  report changes, failures and key metrics.
- Reuse unchanged results. Run every required check and
  inspect the full failure when the summary is ambiguous.
```

For a long training run, I’d use `rtk bypass` with output redirected to a log file to preserve the raw evidence. I’d send Codex the latest metrics and any new errors. If it needs the full traceback, it should read it. The 1,000-token target applies to the first look.

The [paper’s experiment](https://arxiv.org/pdf/2612.05657#page=10) tested a different policy. A hard cap of 2,000 tokens per tool result lowered mean Codex cost per run by 26% with GPT-5.6 Luna and 14% with GPT-5.6 Sol across 30 Terminal-Bench 2.0 tasks. The authors found no statistically detectable change in success rate. Those numbers give me a reason to test a limit on my own tasks.

## Decide when to start a new session

The **prefix** includes the system prompt, instructions and tool definitions. I’ve shortened “accumulated context” to **history** in this plot. In my sample, the running cost of history overtook the prefix on the fourth main call.

<figure class="diagram">
<p class="diagram__title">How the cost grew during my session</p>
<div class="diagram__body">
<img class="diagram__wide" data-inline-svg src="/diagrams/harnesstax/session-growth.svg" alt="Cumulative estimates through the 75 priced main calls. History overtook the prefix by call 4. At call 75 the total was $4.64, including $2.82 for history and $1.01 for the prefix." />
<img class="diagram__narrow" data-inline-svg src="/diagrams/harnesstax/session-growth.narrow.svg" alt="Cumulative estimates through the 75 priced main calls. History overtook the prefix by call 4. At call 75 the total was $4.64, including $2.82 for history and $1.01 for the prefix." />
</div>
<figcaption>Each line shows the running cost through the first 75 main calls. History includes tool results and earlier replies. The total also includes the prefix, user prompts and newly generated output. The lines stop where pricing ends.</figcaption>
</figure>

By call 59, Codex was sending over 120,000 tokens at a time. That’s the point where I’d ask **how much of this history the next step actually needs**.

Here are the checkpoints I’d try. The middle column shows when my session first entered each range. The ranges are my own reminders, and I’d adjust them for the task and model.

| Input per call | First call in range | What I’d do |
| --- | ---: | --- |
| Under 50K | 1 | Continue while the work is related. |
| 50K to 80K | 8 | Check for large or repeated results. |
| 80K to 120K | 24 | Consider compaction at a stopping point. |
| Over 120K | 59 | Consider a handoff before the next task. |

If I’m still debugging a flaky test and the trace rules out three plausible causes, I’d keep the session. If the same fix continues and most earlier logs are stale, [`/compact`](https://developers.openai.com/codex/cli/slash-commands) can summarize the conversation. I’d keep the failure and the command to reproduce it on disk. A summary can lose details, and a rewritten history can disrupt cache reuse.

When I switch to an unrelated task, I’d start fresh. If some work carries over, I’d ask for this handoff first.

```text
Write a short HANDOFF.md for the next session.
Include the goal, completed work and important files.
Record the environment and hardware if they affect the result.
Link to logs, latest results and passing or failing checks.
List failed approaches, open issues and anything unverified.
Finish with the next command to run and what to look for.
```

## Trim the first request

For a task that takes only a few calls, I’d start with **First request**. My 33-token prompt arrived alongside 9,860 tokens of tool definitions, 5,915 tokens of system prompt and **10,407 tokens of instructions**.

| Instruction source | Estimated tokens | Share of first request |
| --- | ---: | ---: |
| Skills list | 4,812 | 18.4% |
| `AGENTS.md` files | 1,641 | 6.3% |
| Permissions | 1,396 | 5.3% |
| Deferred tool names | 802 | 3.1% |
| Other instructions | 1,756 | 6.7% |

### Scope skills to the work

The skills list alone took up almost a fifth of the request. Codex initially sees [skill names, descriptions and paths](https://developers.openai.com/codex/skills). It loads the full instructions when it uses a skill. Shortening the body of every `SKILL.md` would leave that initial list intact.

I’d check overlapping entries before removing any. Two skills with similar names can support different tools. I’d keep the ones I use everywhere available globally and put specialist skills in the relevant repository’s `.agents/skills/` directory.

- **ML research** might need dataset tools, paper reading and experiment tracking.
- **Software engineering** might need test runners, debugging and architecture reviews.
- **Frontend work** might need browser testing and visual audits.
- **Content creation** might need image, video and presentation tools.

### Keep project instructions short

I’d try **500–800 tokens** for the project’s always-loaded `AGENTS.md`. I’d keep the build command, tests, required checks and constraints there. Each longer guide gets a one-line instruction telling Codex when to read it. For example, a research repository could use this layout.

```text
AGENTS.md            # Essential rules and when to read each guide
docs/setup.md        # Read before creating an environment
docs/experiments.md  # Read before training or evaluating a model
docs/release.md      # Read before preparing a release
HANDOFF.md           # Current work and next step
```

If the agent stops recording experiment settings or skips a required test, I’d put that requirement back in the main file.

### Keep approval checks enabled

In [one Terminal-Bench 2.0 experiment](https://arxiv.org/pdf/2612.05657#page=9), enabling delegation in Codex at high reasoning effort tripled cost with no statistically detectable improvement in success. My report’s **Subagents** section showed two automatic reviewers. Their 27 calls covered approval reviews. The delegation experiment gives me no reason to turn those checks off.

I’d also leave the 11 unused tool definitions alone for now. Together they cost about 6¢. A 5% reduction in tool-output cost would save about 13¢, more than twice as much.

## How much could I save?

I used the rounded figures from the report and held every other cost fixed. For example, cutting the \$2.52 spent reading tool outputs by 30% would save about 76¢ on a \$4.64 baseline.

| Cut in tool output cost | New priced total | Total saving |
| ---: | ---: | ---: |
| 20% | \$4.14 | 10.9% |
| 30% | \$3.88 | 16.3% |
| 40% | \$3.63 | 21.7% |
| 50% | \$3.38 | 27.2% |
| 60% | \$3.13 | 32.6% |

To reach my **20–35% goal** through tool results alone, their cost would have to fall by roughly **37–64%**, assuming the same success rate. That’s ambitious. If a shorter result forces Codex to make three more calls to reconstruct the missing context, the saving can disappear.

## How I’d benchmark the changes

First I’d check pricing coverage. HarnessTax accepts [local price overrides](https://github.com/HarnessTax/harnesstax/blob/main/docs/guide.md#what-if-a-model-has-no-price) in `~/.harnesstax/prices.json`. I’d add only rates I can verify. If coverage differs between runs, I’d compare cached input, uncached input and generated tokens separately until I can price both runs consistently.

I’d repeat the same bug fixes and small refactors several times from the same repository revision. I’d hold the model, reasoning effort and acceptance tests fixed. Each configuration adds one change to the previous one. I’d test handoffs last because the timing depends on how much context the other changes have already saved.

| Test | Configuration | What I’d check |
| --- | --- | --- |
| A | Current setup | How much do repeat runs vary? |
| B | A + smaller tool results | Do extra calls eat up the saving? |
| C | B + shorter `AGENTS.md` | Did the agent still run every required check? |
| D | C + project-specific skills | Did the first request shrink? Can Codex find the right skill? |
| E | D + deliberate compaction or handoff | Did fresh input fall? Did Codex repeat a failed approach? |

My main metric would be **cost per successful task**. Add the costs of all attempts, including failures and retries, and divide by the number of tasks that pass the same checks.

For example, suppose the baseline costs \$10 and solves all ten tasks. A change that costs \$8 but solves only seven raises the cost per success from **\$1.00 to \$1.14**. I’d reject that change.

For each run I’d also record completion rate, elapsed time, human interventions, first-request tokens, uncached input tokens, tool-output share and model calls. That makes it easier to explain a change in cost.

Over time I’d compare `rtk gain` with the **Codex** view in `ht all`. If RTK filters more text but the tool-output share stays high, I’d check how often the remaining results were sent. A busy week can raise the total even if each fix got cheaper.

## Takeaways

For a session like mine, I’d prioritize the changes by how much I expect them to help and how easy they are to try.

| Rank | Change | Expected impact | Effort |
| ---: | --- | --- | --- |
| 1 | Narrow tool outputs | Very high | Low |
| 2 | Manage long sessions | High | Low |
| 3 | Scope specialist skills | Medium to high | Medium |
| 4 | Shorten `AGENTS.md` | Medium | Low |
| 5 | Fill pricing gaps | Better measurement | Low |
| 6 | Remove unused tool definitions | Low | Medium |

**Run `ht` at the end of a task.** If a few early results dominate, try narrowing one of them on the next comparable task. If most of the cost comes from the first request, start with skills and project instructions instead.

I’d keep the model, reasoning effort and approval checks in place while I test. I’d keep a change only if **cost per successful task falls** without more failures or manual fixes.
