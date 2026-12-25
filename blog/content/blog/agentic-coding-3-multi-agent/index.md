---
title: "Several AI agents on one job: what a team of agents costs, and where it breaks"
date: 2026-12-25T00:03:00+02:00
draft: false
slug: agentic-coding-3-multi-agent
description: "What a multi-agent AI system is, what each agent sees, what it costs in tokens, how published systems fail, and who built them."
seoTitle: "Multi-Agent AI Systems: Cost and Failure Modes"
images: ["og.png"]
summary: "One of my agents deleted 27 git branches that were never meant to be deleted."
author: admin
categories:
 - Technology
tags:
 - AI
 - Agents
 - LLM
 - Agentic Coding
---

[← Part 2](/blog/agentic-coding-2-the-graph/) · Part 3 of 7 · Part 4, coming soon

One of my agents deleted 27 git branches that were never meant to be deleted. (A branch is a separate line of work in a project's version history.) It had been given a cleanup instruction, and minutes later its lead agent reassigned the task with a different one. The reassignment arrived while the first agent was in the middle of its turn, and it did not stop. It ran the old instruction to the end.

A message cannot reach an agent in the middle of its turn. The agent works through its turn and sees new messages only when the turn ends. So the lead had changed its mind and the worker had not been told. The lead's own lesson was to write a destructive step right the first time and, if anything about it is unsure, to put a gate before it: take an inventory first, and do the deleting only in a second task after the inventory has been read.

This part is about several agents working on one job, and what goes wrong between them. It needs one idea from [part 1](/blog/agentic-coding-1-the-loop/): an agent is a model call in a loop, and every agent in the picture is one of those loops.

## What "multi-agent" means

A **multi-agent system** is several of those loops, each with its own context and its own instructions, that exchange messages. Three shapes come up again and again.

- **Orchestrator and workers.** One agent, the **orchestrator** or lead, splits a job into pieces and hands each piece to a worker (Anthropic calls it a subagent), a separate loop with a fresh context. The workers report back, and the lead puts the answers together. Anthropic describes its research system this way: "a lead agent coordinates the process while delegating to specialized subagents that operate in parallel" ([Anthropic, 2025](https://www.anthropic.com/research/multi-agent-research-system)).
- **Debate.** Several model instances answer the same question, read each other's answers and argue over a few rounds. The paper behind it says the instances "propose and debate their individual responses and reasoning processes over multiple rounds to arrive at a common final answer" ([Du et al. 2023](https://arxiv.org/abs/2305.14325)).
- **A team of roles.** Each agent plays a job, such as product manager, architect, programmer or tester, and they pass work down a line, like a small software company (MetaGPT, in the list below, is the best known).

**What you gain.** Work happens in parallel. Each agent reads only what its piece needs, so its context stays short, and the instructions written for one narrow role can be sharper than instructions written for everything.

**What it costs.** Mostly tokens, the pieces of words a model reads and writes. In Anthropic's data, "agents typically use about 4× more tokens than chat interactions, and multi-agent systems use about 15× more tokens than chats". On coding specifically, the same post says: "most coding tasks involve fewer truly parallelizable tasks than research, and LLM agents are not yet great at coordinating and delegating to other agents in real time."

<div><a href="token-cost-bars.svg"><img src="token-cost-bars.svg" width="880" height="440" loading="lazy" title="Animation: tokens used by a chat, one agent and a team of agents." alt="Animation of three bars, in tokens used. A chat is 1 times, one agent about 4 times and a team of agents about 15 times, by the figures Anthropic published. The bars grow one after the other."></a></div>

*A team of agents costs about 15 times the tokens of a chat, a single agent about 4 times (Anthropic's figures).*

The other costs give this part its title: context is lost between agents, agents disagree or agree about something wrong, and somebody has to check the result, which in many designs nobody does.

## One research question, split three ways

Here is the usual shape, made up as an illustration. The question: *what do three papers on multi-agent debate conclude about when debate helps?*

<div><a href="lead-sees-summaries.svg"><img src="lead-sees-summaries.svg" width="880" height="720" loading="lazy" title="Animation: the lead agent sees only the summaries its workers send back." alt="Animation of a lead agent and three workers. The lead holds the question, the plan and three summaries and never sees the papers. Each worker holds its own brief and paper. Summaries run up to the lead, and the second summary is wrong, shown in red, and is taken in unchecked."></a></div>

*The lead sees only what its workers send back, so one wrong summary reaches it unchecked.*

Anthropic found that the brief matters: without detailed task descriptions, "agents duplicate work, leave gaps, or fail to find necessary information."

Now look for the weak point. Say worker 2 reads a long paper and its summary says "debate improved accuracy on every task", when the paper reports gains on some tasks and none on others. The lead has no way to know. It cannot see the paper, and nothing in the design says that anyone compares the summary with the source. The lead writes a confident answer from a summary that was wrong in one place. That is the gap the earlier paragraph named: somebody has to check the result, and in this design nobody does.

A fix has to be a step in the design. Either the worker returns quotes with locations, so the lead can spot-check a few, or a second agent whose only job is checking reads the sources and the summaries. Either costs more tokens, which is the bill from above, paid on purpose.

## How multi-agent systems fail, counted

Most advice about multi-agent systems is anecdote. One paper counted. Cemri and colleagues collected traces, the full records of what agents said and did, from seven open-source multi-agent frameworks. They built the list of failure modes from 150 traces with expert human annotators, then used another AI model to label the rest by those definitions. Their abstract: "This process identifies 14 unique modes, clustered into 3 categories: (i) system design issues, (ii) inter-agent misalignment, and (iii) task verification" ([Why Do Multi-Agent LLM Systems Fail?](https://arxiv.org/abs/2503.13657), current version v3, October 2025).

The shares below are from Figure 1 of that version, over "1642 MAS execution traces". A later figure over 210 traces gives slightly different shares, so name the version and the base when you quote it. Each mode share is part of its category share, on the same base.

<div><a href="failure-shares.svg"><img src="failure-shares.svg" width="880" height="620" loading="lazy" title="Animation: the share of multi-agent failures in each of three categories." alt="Animation of three bars, the share of labelled failures in each category over 1,642 traces. System design issues 44.2 percent, inter-agent misalignment 32.3 percent, task verification 23.5 percent. A darker part of each bar is one mode inside it."></a></div>

*In 1,642 traces, most failures sit in how the team is set up and how its agents talk. The darker part of each bar is one mode inside the category.*

Read the first two bars together: 44.2% plus 32.3% of the labelled failures sit in how the team is set up and how its members talk. These are failures of open-source frameworks on the benchmarks the authors ran. They do not say what a well-designed team would do, and I do not know that either.

I would file the branch deletion at the top under the second bar: the lead and the worker held different pictures of the job, and nothing made them reconcile before the worker acted. That is a property of the design.

## The case against

Cognition, the company behind the Devin coding agent, wrote a post titled "Don't Build Multi-Agents". Its argument is about context, and it gives two principles: "Share context, and share full agent traces, not just individual messages", and "Actions carry implicit decisions, and conflicting decisions carry bad results". Its example is a Flappy Bird clone split in two: one subagent builds a background that looks like Super Mario Bros, the other builds a bird that "doesn't look like a game asset and it moves nothing like the one in Flappy Bird". Its conclusion: "in 2025, running multiple agents in collaboration only results in fragile systems. The decision-making ends up being too dispersed and context isn't able to be shared thoroughly enough between the agents." ([Cognition, 2025](https://cognition.com/blog/dont-build-multi-agents)).

Anthropic and Cognition do not contradict each other as much as they seem to. Anthropic's lead splits a research question into pieces that, as I read it, do not depend on each other and only read: searching does not change anything. Cognition's example is a write task where every piece must fit every other piece. The more your workers' pieces depend on each other, the more the lead has to share, and the closer you are to a single agent. Part 1's failing test is such a task. Split across a planner, a coder and a tester, the fix would get worse in Cognition's terms: the coder acts on the planner's plan without the reasons behind it, the tester checks the coder's result without what it tried, and each action carries decisions the others never saw.

## Who got here first

<div><a href="who-first.svg"><img src="who-first.svg" width="880" height="760" loading="lazy" title="Animation: nine multi-agent ideas and studies from 2023 and 2025." alt="A timeline of nine entries. In 2023: CAMEL, Generative Agents, multiagent debate, ChatDev, MetaGPT and AutoGen. In 2025: Cemri and colleagues counting failures, Anthropic with a lead and workers, and Cognition with the case against."></a></div>

These ideas came one at a time, from role-playing pairs in 2023 to a count of their failures in 2025. The sources:

- **CAMEL** (Li et al. 2023): two agents take roles, "role-playing", and prompt each other toward a task ([arXiv 2303.17760](https://arxiv.org/abs/2303.17760)).
- **Generative Agents** (Park et al. 2023): "computational software agents that simulate believable human behavior" in a simulated town ([arXiv 2304.03442](https://arxiv.org/abs/2304.03442)). It is a simulation. **CrewAI** is an open-source Python framework for the team-of-roles shape ([repository](https://github.com/crewAIInc/crewAI), [documentation](https://docs.crewai.com)).
- **Multiagent debate** (Du et al. 2023): the debate shape above ([arXiv 2305.14325](https://arxiv.org/abs/2305.14325)).
- **ChatDev** (Qian et al. 2023): "specialized agents driven by large language models (LLMs) are guided in what to communicate (via chat chain)" ([arXiv 2307.07924](https://arxiv.org/abs/2307.07924)).
- **MetaGPT** (Hong et al. 2023): the team-of-roles shape; it "encodes Standardized Operating Procedures (SOPs) into prompt sequences" ([arXiv 2308.00352](https://arxiv.org/abs/2308.00352)).
- **AutoGen** (Wu et al. 2023): a framework "that allows developers to build LLM applications via multiple agents that can converse with each other to accomplish tasks" ([arXiv 2308.08155](https://arxiv.org/abs/2308.08155)).
- **Cemri et al.** (2025) counted how these systems fail, above ([arXiv 2503.13657](https://arxiv.org/abs/2503.13657)).
- **Anthropic's research system** (June 2025): the orchestrator-and-workers shape, with its token costs measured and published, from Anthropic's own data ([post](https://www.anthropic.com/research/multi-agent-research-system)).
- **Cognition's "Don't Build Multi-Agents"** (June 2025): the counter-argument ([post](https://cognition.com/blog/dont-build-multi-agents)).

## What to take away

- Use more than one agent when the job splits into parts that do not depend on each other, and when the answer is worth many times the tokens. Anthropic measured about 15× a chat.
- For jobs where every part must fit every other part, such as most coding, start with one agent. Add a second only when you can say what it gains.
- Write each worker's brief as if the worker knew nothing: the goal, the output you want, the tools, and where its job ends.
- Give someone ownership of checking. Have workers return quotes with locations, or add a checker whose only job is to compare the summaries with the sources.
- When a team of agents goes wrong, look first at the setup and at what passes between agents; in one count, 44.2% of failures were in system design and 32.3% between agents, over 1,642 traces.

[← Part 2](/blog/agentic-coding-2-the-graph/) · Part 3 of 7 · Part 4, coming soon
