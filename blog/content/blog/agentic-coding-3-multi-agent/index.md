---
title: "Several AI agents on one job: what a team of agents costs, and where it breaks"
date: 2026-12-24T10:15:00+02:00
draft: true
slug: agentic-coding-3-multi-agent
description: "A multi-agent system is several model loops that pass messages. What each agent sees, what it costs in tokens, how published systems fail, and who built them first, from someone who runs a team of agents."
author: admin
categories:
 - Technology
tags:
 - AI
 - Agents
 - LLM
 - Agentic Coding
---

One of my agents deleted 27 git branches that were never meant to be deleted. (A branch is a separate line of work in a project's version history.) It had been given a cleanup instruction, and minutes later its lead agent reassigned the task with a different one. The reassignment arrived while the first agent was in the middle of its turn, and it did not stop. It ran the old instruction to the end.

A message cannot reach an agent in the middle of its turn. The agent works through its turn and sees new messages only when the turn ends. So the lead had changed its mind and the worker had not been told. The lead's own lesson was to write a destructive step right the first time and, if anything about it is unsure, to put a gate before it: take an inventory first, and do the deleting only in a second task after the inventory has been read.

That is the topic of this part: several agents working on one job, and what goes wrong between them. This is part 3 of a series for people who are new to agentic coding. It needs one idea from part 1: an **agent** is a model call in a loop. A model reads text, which is counted in **tokens**, pieces of words, and the amount it can read at once is its **context window**. The agent's **harness**, the program around the model, runs the tools it asks for (functions such as "run the tests") and keeps the conversation. In this part, every agent in the picture is one of those loops.

## What "multi-agent" means

A **multi-agent system** is several of those loops, each with its own context and its own instructions, that exchange messages. Three shapes come up again and again.

- **Orchestrator and workers.** One agent, the **orchestrator** or lead, splits a job into pieces and hands each piece to a worker (Anthropic calls it a subagent), a separate loop with a fresh context. The workers report back, and the lead puts the answers together. Anthropic describes its research system this way: "a lead agent coordinates the process while delegating to specialized subagents that operate in parallel" ([Anthropic, 2025](https://www.anthropic.com/research/multi-agent-research-system)).
- **Debate.** Several model instances answer the same question, read each other's answers and argue over a few rounds. The paper behind it says the instances "propose and debate their individual responses and reasoning processes over multiple rounds to arrive at a common final answer" ([Du et al. 2023](https://arxiv.org/abs/2305.14325)).
- **A team of roles.** Each agent plays a job, such as product manager, architect, programmer or tester, and they pass work down a line, like a small software company (MetaGPT, in the list below, is the best known).

**What you gain.** Work happens in parallel. Each agent reads only what its piece needs, so its context stays short, and the instructions written for one narrow role can be sharper than instructions written for everything.

**What it costs.** Mostly tokens. In Anthropic's data, "agents typically use about 4× more tokens than chat interactions, and multi-agent systems use about 15× more tokens than chats". The same post says what kind of work pays for it: "For economic viability, multi-agent systems require tasks where the value of the task is high enough to pay for the increased performance." And on coding specifically: "most coding tasks involve fewer truly parallelizable tasks than research, and LLM agents are not yet great at coordinating and delegating to other agents in real time." (LLM: large language model.)

<div><a href="token-cost-bars.svg"><img src="token-cost-bars.svg" width="880" height="440" loading="lazy" title="Animation: tokens used by a chat, one agent and a team of agents. Tap for full size." alt="Animation of three bars, in tokens used. A chat is 1 times, one agent about 4 times and a team of agents about 15 times, by Anthropic's own figures. The bars grow one after the other."></a></div>

*A team of agents costs about 15 times the tokens of a chat, a single agent about 4 times (Anthropic's figures).*

The other costs are the ones that give this part its title. Context is lost between agents. Agents disagree, or agree about something wrong. And somebody has to check the result, and in many designs nobody does.

## One research question, split three ways

Here is the usual shape, as an illustration (it is not a log of a real run). The question: *what do three papers on multi-agent debate conclude about when debate helps?*

<div><a href="lead-sees-summaries.svg"><img src="lead-sees-summaries.svg" width="880" height="720" loading="lazy" title="Animation: the lead agent sees only the summaries its workers send back. Tap for full size." alt="Animation of a lead agent and three workers. The lead holds the question, the plan and three summaries and never sees the papers. Each worker holds its own brief and its own paper, and not the plan. All four boxes are dashed, each one agent's own context. Briefs run down to the workers, the workers read, and three summaries run back up. The second summary is wrong, shown in red, and the lead takes it in unchecked."></a></div>

*The lead sees only what its workers send back, so one wrong summary reaches it unchecked.*

Anthropic found that the brief matters more than it looks: "Each subagent needs an objective, an output format, guidance on the tools and sources to use, and clear task boundaries. Without detailed task descriptions, agents duplicate work, leave gaps, or fail to find necessary information."

Now look for the weak point. Say worker 2 reads a long paper and its summary says "debate improved accuracy on every task", when the paper reports gains on some tasks and none on others. The lead has no way to know. It cannot see the paper, and nothing in the design says that anyone compares the summary with the source. The lead writes a confident answer from a summary that was wrong in one place. That is the gap the earlier paragraph named: somebody has to check the result, and in this design nobody does. It is easy to leave that hole in a design that looks tidy on paper.

A fix has to be a step in the design. Either the worker returns quotes with locations, so the lead can spot-check a few, or a second agent whose only job is checking reads the sources and the summaries. Either costs more tokens, which is the bill from above, paid on purpose.

## How multi-agent systems fail, counted

Most advice about multi-agent systems is anecdote. One paper counted. Cemri and colleagues collected traces, the full records of what agents said and did, from seven open-source multi-agent frameworks. They built the list of failure modes from 150 traces with expert human annotators, then used another AI model to label the rest by those definitions. Their abstract: "This process identifies 14 unique modes, clustered into 3 categories: (i) system design issues, (ii) inter-agent misalignment, and (iii) task verification" ([Why Do Multi-Agent LLM Systems Fail?](https://arxiv.org/abs/2503.13657), current version v3, October 2025).

The shares below are from Figure 1 of that version, which reports the prevalence of each mode "in our analysis of 1642 MAS execution traces". The category names changed between versions (the first version said "specification and system design failures"), and a later figure over a smaller set of 210 traces gives slightly different shares, so name the version and the base when you quote it. The mode shares are parts of the category share, on the same base: in Figure 1 the five modes of the first category add up to its 44.2%.

<div><a href="failure-shares.svg"><img src="failure-shares.svg" width="880" height="620" loading="lazy" title="Animation: the share of multi-agent failures in each of three categories. Tap for full size." alt="Animation of three bars, the share of labelled failures in each category over 1,642 traces. System design issues 44.2 percent, inter-agent misalignment 32.3 percent, task verification 23.5 percent. A darker part of each bar is one mode inside it: step repetition 15.7 percent, reasoning-action mismatch 13.2 percent, incorrect verification 9.1 percent."></a></div>

*In 1,642 traces, most failures sit in how the team is set up and how its agents talk. The darker part of each bar is one mode inside the category.*

Read the first two bars together: 44.2% plus 32.3% of the labelled failures sit in how the team is set up and how its members talk. The paper also reports "41% to 86.7% failure rate" across the seven systems it studied. These are failures of open-source frameworks on the benchmarks the authors ran. They do not say what a well-designed team would do, and I do not know that either.

I would file the branch deletion at the top under the second bar: the lead and the worker held different pictures of the job, and nothing made them reconcile before the worker acted. That is a property of the design.

## The case against

Cognition, the company behind the Devin coding agent, wrote a post titled "Don't Build Multi-Agents". Its argument is about context, and it gives two principles: "Share context, and share full agent traces, not just individual messages", and "Actions carry implicit decisions, and conflicting decisions carry bad results". Its example is a Flappy Bird clone split in two: one subagent builds a background that looks like Super Mario Bros, the other builds a bird that "doesn't look like a game asset and it moves nothing like the one in Flappy Bird". Its conclusion: "in 2025, running multiple agents in collaboration only results in fragile systems. The decision-making ends up being too dispersed and context isn't able to be shared thoroughly enough between the agents." ([Cognition, 2025](https://cognition.com/blog/dont-build-multi-agents)).

Anthropic and Cognition do not contradict each other as much as they seem to. Anthropic's lead splits a research question into pieces that, as I read it, do not depend on each other and only read: searching does not change anything. Cognition's example is a write task where every piece must fit every other piece. The more your workers' pieces depend on each other, the more the lead has to share, and the closer you are to a single agent.

## Who got here first

This list is dense. Skip to the takeaways if you only want the practice.

- **AutoGen** (Wu et al. 2023) is a framework "that allows developers to build LLM applications via multiple agents that can converse with each other to accomplish tasks" ([arXiv 2308.08155](https://arxiv.org/abs/2308.08155)).
- **CAMEL** (Li et al. 2023) has two agents take roles, "role-playing", and prompt each other toward a task, as a way to build "scalable techniques to facilitate autonomous cooperation among communicative agents" ([arXiv 2303.17760](https://arxiv.org/abs/2303.17760)).
- **MetaGPT** (Hong et al. 2023) is the team-of-roles shape. It "encodes Standardized Operating Procedures (SOPs) into prompt sequences", so that agents with set roles can "verify intermediate results and reduce errors" ([arXiv 2308.00352](https://arxiv.org/abs/2308.00352)).
- **ChatDev** (Qian et al. 2023) is a chat-based software development framework in which "specialized agents driven by large language models (LLMs) are guided in what to communicate (via chat chain)" ([arXiv 2307.07924](https://arxiv.org/abs/2307.07924)).
- **Multiagent debate** (Du et al. 2023) is the debate shape, above. It reports that the approach "significantly enhances mathematical and strategic reasoning across a number of tasks" ([arXiv 2305.14325](https://arxiv.org/abs/2305.14325)).
- **Generative Agents** (Park et al. 2023) puts "computational software agents that simulate believable human behavior" in a simulated town ([arXiv 2304.03442](https://arxiv.org/abs/2304.03442)); it is a simulation, not a work tool. **CrewAI** is an open-source Python framework for the team-of-roles shape ([repository](https://github.com/crewAIInc/crewAI), [documentation](https://docs.crewai.com)).
- **Anthropic's research system** (June 2025) is the orchestrator-and-workers shape, with its token costs measured and published ([post](https://www.anthropic.com/research/multi-agent-research-system)). Its figures are from Anthropic's own data.
- **Cognition's "Don't Build Multi-Agents"** (June 2025) is the counter-argument ([post](https://cognition.com/blog/dont-build-multi-agents)).
- **Cemri et al.** (2025) counted how these systems fail, above ([arXiv 2503.13657](https://arxiv.org/abs/2503.13657)).

## What to take away

- Use more than one agent when the job splits into parts that do not depend on each other, and when the answer is worth many times the tokens. Anthropic measured about 15× a chat.
- For jobs where every part must fit every other part, such as most coding, start with one agent. Add a second only when you can say what it gains.
- Write each worker's brief as if the worker knew nothing: the goal, the output you want, the tools, and where its job ends.
- Give someone ownership of checking. Have workers return quotes with locations, or add a checker whose only job is to compare the summaries with the sources.
- When a team of agents goes wrong, look first at the setup and at what passes between agents, not at the model: in one count, 44.2% of failures were in system design and 32.3% between agents, over 1,642 traces.
