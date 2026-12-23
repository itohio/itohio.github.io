---
title: "Building Multi-Agent AI That Gets Better Over Time"
date: 2026-09-14
description: "Without structure, multi-agent AI systems degrade on the second iteration. With the right architecture — skill files, self-reflective agents, production signal feedback — they improve instead."
draft: false
toc: true
categories:
  - Software Engineering
  - AI
tags:
  - ai
  - machine-learning
  - agentic-ai
  - multi-agent
  - software-engineering
  - llm
  - orchestration
  - prompt-engineering
keywords: ["multi-agent AI systems", "AI orchestration architecture", "self-reflective AI agents", "AI discipline production", "vibe coding problems AI", "multi-agent LLM architecture", "AI systems that improve", "skill files AI", "AI context drift"]
---

One of my agents ran a new gate on a commit that had already landed, and the gate refused it.

The commit sat on the main branch of a private project of mine, and its author field carried my work address, not my own. The verifier who accepted it had checked that it was signed, and never looked at who wrote it. The gate is a script that runs before a push leaves my machine. It now compares author, committer and signing key with my own identity. On that commit it printed one line: the author's address was not mine.

A rule had said to use my own identity. The refusal came hours late, and it covered only half of what went wrong. The other half comes at the end.

I've watched developers rebuild the same AI agent three times in a sprint. Different model, different prompt, same degrading output by iteration two. The code works. Once.

That's vibe coding. It looks productive. The demo is great. By the fourth change request, nobody knows why anything works and the context window is a garbage heap of contradictions.

With AI systems specifically, this failure mode is invisible until it isn't. The model doesn't tell you when its context has drifted. It doesn't flag when a previous decision has been silently overridden. It just produces output that was technically coherent at turn 3 and confidently wrong at turn 23.

## What AI does to itself without structure

Single-turn AI is well understood. Multi-agent systems, run without discipline, do something more interesting: they accumulate contradictions. An agent in turn 8 overrides a constraint set in turn 2 without noticing. A specialized subagent optimizes for its own goal and produces output that undermines the coordinator above it. Goals drift. Rules get forgotten. The system "works" in the sense that it produces output, and the output looks reasonable until you look closely.

The real problem is that this looks like success. Especially on the first iteration.

Without observable state and explicit, persistent constraints, an AI orchestration system is a condom between production and an LLM. It's a filter. A very expensive one.

So I tried the obvious fixes, one after another.

## The architecture that makes improvement possible

The insight I arrived at was embarrassingly mundane: the AI needs to be able to read its own past decisions.

Not as conversation history. As structured, durable knowledge. Markdown files with rules. Domain knowledge in readable form. Decisions logged with the reasoning that produced them. A record of what worked, what didn't, and why — maintained by the system itself.

In practice, this looks like single-responsibility skill files: one file per concern, each containing rules, constraints, and accumulated learning. The AI reads them, executes against them, and updates them based on outcomes. Not every run. When something breaks, or when the output diverges from what it should have been. The file becomes a living record.

Multi-agent hierarchies built on this foundation behave differently than flat orchestration graphs. A specialized LLM with a well-maintained domain knowledge file gets better at its job over repeated runs. The coordinator above it can rely on consistent behavior and focus on coordination, not error-correction. The goals and constraints survive past 20 turns because they're not in the context window. They're in the files.

## Closing the feedback loop with production signals

The second piece is observability. Not for humans — for the AI manager.

Sentry tells you what broke. Grafana tells you how the system is behaving. Logs tell you what actually happened. Mixpanel tells you what users are doing. Intercom or Canny tells you what they're complaining about and asking for.

These aren't monitoring dashboards anymore. They're inputs. The AI manager reads production signals, identifies patterns, and decides whether current behavior is correct relative to the goals. When it isn't, it updates the relevant skill file. The next run is better informed than the last.

## A different model of what an AI manager does

Most AI orchestration I've seen is defensive. The AI manager sits between a user request and the underlying LLMs and tries not to break anything. It's a moderately intelligent proxy.

What I'm describing is different. The AI manager as actual orchestrator: reading signals from across the production stack, holding constraints that survive beyond any single session, coordinating specialized LLMs that each maintain their own domain expertise, driving improvement instead of just maintaining coherence. Hierarchical. Self-reflective. The goals don't drift because they're stored, not inferred from whatever happens to be in the context window this turn.

## A rule that existed and was ignored

I asked more than once for a bar beside each lead agent's name showing what it spent and how active it was. What I got measured who had authored the accepted pieces, and leads author nothing, so it was green forever. The lead had tidied my request and dropped the two measures I named, though a rule already said to pass my words on whole.

## Writing down what I want

So I wrote goals down the way a company writes OKRs: an outcome, key results I can check, one file each. Agents need this more than people do, and again every time, because a model that has read a goal drifts toward whatever is in front of it. So the goal rides along: every task opens with its objective, in full. And the tool refuses to mark a goal done while a key result is open.

A goal is a place I want to be. A task is a step, and agents mix them up. A lead agent proposed closing a parent objective as done because its subtasks were accepted, while two of its done-when steps had not landed. Another time the agent I talk to had to tell a lead: do not narrow the done-when. And a goal with no live task is on no list. It is invisible.

What helps is reminding. Every message to an agent carries its role's skills again, a progress check runs every 30 minutes, and SOLID, five old principles for easy-to-change code, is in every agent's skills.

## Where it broke

Skill files fixed the memory. They did not fix the obedience.

A cleanup job deleted two firmware images it should not have touched. A link to a private repo went live and answered 404. A preview server left running broke another agent's check.

Then a reviewer, in a session of its own, told me why work kept getting stuck: a task ends at accepted, whether or not its code ever landed. Some 2,300 were accepted in three weeks, none marked landed, and 29 of 124 landing jobs stopped part-way, 11 of them because the main branch had moved.

## The turn: structure the model cannot edit

A model can ignore a sentence. It cannot ignore a refused push. A structure is hard.

<div><a href="steering.svg"><img src="steering.svg" width="1100" height="1180" loading="lazy" title="Diagram: soft steering and hard structure. Tap for full size." alt="Diagram of two ways to steer an AI agent: prompts, skills and examples are soft and shape what the model wants, but it can walk around them; hooks, lints, static checks, permissions, task states and locks are a hard structure that decides what reaches the push, the merge and the verdict"></a></div>

In the repos I publish from, a hook checks every push for author, signing key and internal paths before it leaves my machine. On two repos a commit is refused unless a verifier's report for it exists. The verifier is a second agent, in a separate session with a fresh context, that checks a claim against evidence it gathers itself. It usually runs the same model as the builder; a different model is what I want next. One verifier reran my builder's claim about a motion filter on forty random seeds instead of one. It held in 19 of 80. The code stayed. The claim went.

Not all of it is hard. The lock that keeps two heavy builds apart is a habit the agents keep, and "a verifier never edits what it checks" is a sentence. When a rule keeps getting broken I don't want a louder sentence. I want a check.

## How far is this from self-driving?

Ask me how far this is from the system I want, one that learns, evolves and gets better without me, and the comments are the honest answer. Two comments on a pull request of mine went out from my work account, and the tool that posted them has no gate, only a sentence in a guide. Pushes are guarded now. That path is not.

I am still the router for hardware, approvals and taste. Lessons become rules when I read an incident. No measure I know of has started a change on its own. The goal I wrote for this tool says the team steers itself; none of its five key results is at target, and the one counting tasks that need no nudge has never been measured. A rule says every reject names its failure mode from a published list ([Cemri and colleagues](https://arxiv.org/abs/2503.13657)) and a weekly report counts them. About one verdict in seven has the line, and no weekly report exists. One number did move: known SOLID violations fell from about 60 to 12, because someone counted.

## Where it started

A folder of markdown files. Company rules. Project notes. Client context. A few prompts. Research results.

No architecture decision. No orchestration framework. Just the habit of writing things down in a way the AI could read back. That habit, scaled and formalized — structured skill files, self-evaluation loops, production signal ingestion — is the foundation of everything above.

The architecture wasn't designed. It emerged from doing the obvious thing consistently.

That folder is still the core. Around it grew the scripts that refuse.

A few steps from truly autonomous AI systems. Currently at: a folder of markdown files and enough discipline to not let the AI lie to itself.

<div><a href="loop.svg"><img src="loop.svg" width="1100" height="1390" loading="lazy" title="Diagram: the loop as it is, and the ideal. Tap for full size." alt="Diagram in seven rows of how the loop works as it is beside the ideal: goals with a measure, a goal with no live task raising an alarm, every path out through a gate, limits on every role, done meaning landed, lessons that become gates, and measures that propose changes"></a></div>
