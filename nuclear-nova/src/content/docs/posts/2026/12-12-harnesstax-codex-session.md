---
title: "How I use HarnessTax to tune Codex"
date: 2026-12-12
author: BZ
description: "Tool results accounted for 54% of the estimated cost of a Codex session. Here’s how I read the report, decide what to change and test whether the agent still gets the job done."
categories:
  - AI ENGINEERING
tags:
  - codex
  - harnesstax
  - coding-agents
  - prompt-caching
---

[HarnessTax](https://github.com/HarnessTax/harnesstax) reads the logs my coding agent already keeps. It estimates how much of a session’s cost came from my prompts, instructions, tool results and the model’s own replies.

I tried the plugin on a sample Codex session. For the calls HarnessTax could price, **my prompts accounted for 11¢** at API rates. Reading tool results accounted for **\$2.52**.

If I could cut the cost of tool results by just 5%, I’d save about 13¢ with everything else held fixed. That’s more than the cost of all my prompts combined. I’d start by changing what the tools return.

<!-- more -->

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

I drew both plots below using rounded figures from that session. I keep the dashboard HTML private because it can contain command text and project paths.

## Read the cost split before changing anything

My sample report showed **\$4.64 at API rates**. Of 108 model calls, HarnessTax could price 75. The other six main calls and 27 automatic review calls had no price. I treat that figure as a partial estimate, separate from my subscription bill.

<figure class="diagram">
<p class="diagram__title">Where the estimated $4.64 went</p>
<div class="diagram__body">
<img class="diagram__wide" data-inline-svg src="/diagrams/harnesstax/session-cost.svg" alt="Tool outputs account for 54.3% of the priced session, followed by new model output at 15.2% and instructions at 11.3%. My prompts account for 2.4%." />
<img class="diagram__narrow" data-inline-svg src="/diagrams/harnesstax/session-cost.narrow.svg" alt="Tool outputs account for 54.3% of the priced session, followed by new model output at 15.2% and instructions at 11.3%. My prompts account for 2.4%." />
</div>
<figcaption>My session, split into individual cost categories using HarnessTax 0.1.4. Values are rounded independently. Less than a cent of input was absent from the log.</figcaption>
</figure>

Three entries in the report changed my priorities.

- **Tool outputs cost \$2.52.** Codex can include the same command output in many requests. Each appearance counts.
- **Accumulated context cost \$2.82.** This includes the \$2.52 above, plus previous replies and reasoning. Adding the two rows would count tool results twice.
- **Eleven unused tools cost 6¢.** Their definitions took up space in the requests. Removing all eleven would have little effect on this session.

There’s another easy way to double count. The **Tools** section shows \$3.53 because it groups each tool’s definition, the calls the model wrote and the results it received. That’s [another view of the same costs](https://github.com/HarnessTax/harnesstax/blob/main/docs/method.md#the-report).

### Why a high cache hit rate can still be expensive

I checked the token counters in the Codex log. About **96.4% of input tokens** across the main calls came from the prompt cache. On the 75 priced calls, cached input cost \$2.76, fresh input cost \$1.18 and new output cost \$0.70.

A test log can count as both a tool result and cached input. Caching discounts each read, but the same long log can still appear in dozens of requests. That’s why I’d look at what Codex keeps sending even when the cache hit rate looks excellent.

## Limit what tools send back

In **Most expensive tool output**, I compare **Tokens** with **Times sent**. A single tool call returned about 12,000 tokens. Codex included the result in 79 requests. That one result accounted for about 53¢. The five most expensive results together accounted for 29% of the priced total.

When a test fails, I want the test name, exit status, failed assertion and path to the full log. If the assertion points into a parser, Codex can read that function and the failing input next. On a retry I want to know whether the failure changed.

I already use [RTK](https://github.com/rtk-ai/rtk) to filter shell output. `rtk gain` estimates how much command output it removed. HarnessTax shows how much the remaining output cost over the rest of the session.

Here’s the first change I’d test in [`AGENTS.md`](https://developers.openai.com/codex/guides/agents-md).

```markdown
## Working with tool output

- Search before reading a large file. Return matching lines
  with paths and line numbers.
- Aim for 1,000 tokens on the first exploratory read.
  Expand it when a decision needs more evidence.
- Filter JSON and directory listings before returning them.
  Avoid bundling several large results into one reply.
- Keep full logs on disk. Report changes, failures and key
  metrics instead of printing the log on every poll.
- Reuse unchanged results. Run every required check and
  inspect the full failure when the summary is ambiguous.
```

I’d treat 1,000 tokens as a starting point. If a database migration depends on an earlier schema change, I want Codex to read both migrations in full.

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

Over 81 main calls, the input grew from about 26,000 to 144,000 tokens without compaction. Near the end, a single request had roughly 133,000 uncached input tokens. That call had no price in my report, so its cost is missing from the plot.

How much of that history would the next task actually need?

- **Keep the session** while a fix depends on the failing trace and the alternatives the agent just ruled out.
- **Use [`/compact`](https://developers.openai.com/codex/cli/slash-commands)** when the same task continues but most earlier output is stale. Compaction summarizes prior turns. It can lose details, so I’d keep the failing example and test command available.
- **Start fresh** when the next task needs little of the conversation. I’d ask Codex for a short handoff before switching.

Here’s the handoff prompt I’d use.

```text
Write HANDOFF.md for the next session. Include the goal,
changed files, last passing and failing checks, approaches
already ruled out and the next command to run. Link to
the logs. Flag anything you haven't verified.
```

## Trim the first request

For a task that takes only a few calls, I’d start with **First request**. My opening prompt was about 33 tokens. Codex added roughly 10,400 tokens of instructions, 9,900 tokens of tool definitions and another 5,900 for the system prompt.

I can change two parts of those instructions.

**The skills list used about 4,800 tokens**, or 18% of the first request. Codex initially sees [skill names, descriptions and paths](https://developers.openai.com/codex/skills). It loads the full instructions when it uses a skill. I’d compare overlapping entries, keep everyday skills available globally and put specialist skills in the relevant repository’s `.agents/skills/` directory.

**Project guidance used about 1,600 tokens.** I’d try keeping `AGENTS.md` to 500–800 tokens covering the build, tests, required checks and project constraints. Long setup guides and task-specific procedures can live in linked files. The instruction telling the agent when to read each file stays in `AGENTS.md`.

I’d keep approval checks enabled. Both entries under **Subagents** were automatic reviewers. I’d evaluate the cost and usefulness of delegated coding work separately.

## Test one change at a time

If the cost of tool results fell by 30% and everything else stayed fixed, I’d save about 76¢, or 16% of the priced total. To reach a 20–35% reduction from tool results alone, I’d have to cut their cost by roughly 37–64%. That’s an ambitious target, especially if shorter results lead to more calls.

Before comparing runs, I’d check the pricing notes. HarnessTax accepts [local price overrides](https://github.com/HarnessTax/harnesstax/blob/main/docs/guide.md#what-if-a-model-has-no-price) in `~/.harnesstax/prices.json`. I’d add only rates I can verify. For models with unknown rates, I’d compare cached input, fresh input and output tokens separately.

I’d repeat the same bug fixes and small refactors from the same repository revision, with the model, reasoning effort and acceptance tests fixed. I’d start with my current setup, then add one change at a time.

1. **Narrow tool results.** Did the cost of tool outputs fall? Did extra calls cancel out the saving?
2. **Shorten project guidance.** Did the first request shrink? Did the agent still run the required checks?
3. **Scope specialist skills.** Did the skills list shrink? Could Codex still find the right skill?
4. **Compact or hand off.** Did fresh input fall? Did the agent repeat a failed approach?

My main metric would be **cost per successful task**. Add the costs of all attempts, including failures and retries, and divide by the number of tasks that pass the same checks.

For example, suppose the baseline costs \$10 and solves all ten tasks. A change that costs \$8 but solves only seven raises the cost per success from \$1.00 to \$1.14. I’d track elapsed time and how often I had to intervene, too.

Once I’ve tested a change, I’d use the **Codex** filter in **Where the cost goes** to see whether the same expense shows up across sessions. **Cost by week** helps me spot a change worth investigating. A busy week can raise the total even if each fix got cheaper.

## Takeaways

- **Start with `ht`.** Check which calls have prices, then compare the size of each expensive result with how often Codex sent it.
- **Match the change to the report.** If history dominates, narrow tool output or hand off completed work. If the first request dominates, review skills and project instructions.
- **Compare completed work.** Use `ht all` to check costs. Keep a change when cost per success falls without more failures or manual fixes.
