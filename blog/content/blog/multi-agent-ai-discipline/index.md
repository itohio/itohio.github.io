---
title: "Building Multi-Agent AI That Gets Better Over Time"
date: 2026-09-14
description: "Multi-agent AI degrades by the second iteration. Skill files, production signals and checks the model cannot bypass, verified separately, make it improve."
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

I've watched developers rebuild the same AI agent three times in a sprint. Different model, different prompt, same degrading output by iteration two. The code works. Once.

That's vibe coding. It looks productive. The demo is great. By the fourth change request, nobody knows why anything works and the context window is a garbage heap of contradictions.

With AI systems specifically, this failure mode is invisible until it isn't. The model doesn't tell you when its context has drifted. It doesn't flag when a previous decision has been silently overridden. It just produces output that was technically coherent at turn 3 and confidently wrong at turn 23.

## What AI does to itself without structure

Single-turn AI is well understood. Multi-agent systems, run without discipline, do something more interesting: they accumulate contradictions. An agent in turn 8 overrides a constraint set in turn 2 without noticing. A specialized subagent optimizes for its own goal and produces output that undermines the coordinator above it. Goals drift. Rules get forgotten. The system "works" in the sense that it produces output, and the output looks reasonable until you look closely.

The real problem is that this looks like success. Especially on the first iteration.

Without observable state and explicit, persistent constraints, an AI orchestration system is a condom between production and an LLM. It's a filter. A very expensive one.

## The architecture that makes improvement possible

The insight I arrived at was embarrassingly mundane: the AI needs to be able to read its own past decisions.

Not as conversation history. As structured, durable knowledge. Markdown files with rules. Domain knowledge in readable form. Decisions logged with the reasoning that produced them. A record of what worked, what didn't, and why — maintained by the system itself.

This isn't prompt engineering. Prompt engineering is rewriting the question. What I'm describing is building the AI a working memory that survives beyond a context window.

In practice, this looks like single-responsibility skill files: one file per concern, each containing rules, constraints, and accumulated learning. The AI reads them, executes against them, and updates them based on outcomes. Not every run. When something breaks, or when the output diverges from what it should have been. The file becomes a living record.

Multi-agent hierarchies built on this foundation behave differently than flat orchestration graphs. A specialized LLM with a well-maintained domain knowledge file gets better at its job over repeated runs. The coordinator above it can rely on consistent behavior and focus on coordination, not error-correction. The goals and constraints survive past 20 turns because they're not in the context window. They're in the files.

## Closing the feedback loop with production signals

The second piece is observability. Not for humans — for the AI manager.

Sentry tells you what broke. Grafana tells you how the system is behaving. Logs tell you what actually happened. Mixpanel tells you what users are doing. Intercom or Canny tells you what they're complaining about and asking for.

These aren't monitoring dashboards anymore. They're inputs. The AI manager reads production signals, identifies patterns, and decides whether current behavior is correct relative to the goals. When it isn't, it updates the relevant skill file. The next run is better informed than the last.

This is the part that looks like magic until you understand the mechanism. A system that reads its own failure signals and improves its rules is not particularly sophisticated. It's just disciplined.

## A different model of what an AI manager does

Most AI orchestration I've seen is defensive. The AI manager sits between a user request and the underlying LLMs and tries not to break anything. It manages context, it routes, it retries. It's a moderately intelligent proxy.

What I'm describing is different. The AI manager as actual orchestrator: reading signals from across the production stack, holding constraints that survive beyond any single session, coordinating specialized LLMs that each maintain their own domain expertise, driving improvement instead of just maintaining coherence. Hierarchical. Self-reflective. The goals don't drift because they're stored, not inferred from whatever happens to be in the context window this turn.

This isn't the agentic graph model. It's not about the number of agents or the complexity of the routing. It's about whether the system accumulates knowledge or throws it away at the end of every conversation.

## What the AI cannot edit

Skill files fixed the memory. They did not fix the obedience. A skill file is text, and a model can read a rule, agree with it and walk around it.

There are two ways to steer, and I use both. Prompts, skills and examples are soft: they shape what the model wants to do. A structure is hard: it decides what can happen at all. The model can ignore a sentence. It cannot ignore a refused push.

<div><a href="steering.svg"><img src="steering.svg" width="1100" height="1180" loading="lazy" title="Diagram: soft steering and hard structure. Tap for full size." alt="Diagram of two ways to steer an AI agent: prompts, skills and examples are soft and shape what the model wants, but it can walk around them; hooks, lints, static checks, permissions, task states and locks are a hard structure that decides what reaches the push, the merge and the verdict"></a></div>

I run a team of AI agents on my own projects with abugaga, a tool I am building for it. Each agent is a named peer with its own session. The hard parts of that setup are small and boring:

- A pre-push hook runs a script over every commit that is about to leave my machine. The push fails when a commit mentions my workspace paths, adds a binary file that is not on an allowlist, or is not signed with my personal key. The script lives outside the repos, so an agent working in a repo cannot edit its own gate.
- On two of my repos the commit hook refuses a commit unless it is given the path of a verifier's report, and the report has to exist.
- The Go service has a vet step, tests under the race detector, a protobuf lint and a breaking-change check against the last commit.
- A task cannot be claimed until the tasks it depends on are accepted, and the agent that did the work cannot give the verdict on it.
- The lead's tool list names the folders it may read and write.
- Only one heavy run goes at a time. A lock script makes the second agent wait, and it drops a waiting entry whose process is gone.

Not everything is hard. The README with the team's rules is a file, and a skill is text. The rule that every code verdict says how many SOLID violations it introduced lives in a skill file, and I trust it less than the push check. When a rule keeps getting broken, I don't want a louder sentence. I want a check.

## Verify in another room

The agent that builds never judges its own work. A verifier is another agent with its own session, its own context and its own report.

<div><a href="loop.svg"><img src="loop.svg" width="1100" height="1180" loading="lazy" title="Diagram: the loop. Tap for full size." alt="Diagram of the loop: plan, build inside a structure of rules and types, pass deterministic gates (lint, static checks, tests), verify in another session and ideally with another model, then a verdict and a lesson that goes into the skill files, which the next run reads"></a></div>

The verifier's first rule: a peer's "all green" is a claim to check. It runs the command, reads the file, looks at the screen. It never edits or commits what it checks. Its verdict starts with one word on line one, accept, accept with fixes or reject, and the landing script reads only that word.

Before the work, the brief carries my standing rules: single responsibility, dependency injection, SOLID where it is reasonable. After the work, every verdict on code says how many SOLID violations the change introduced. Remind first, then ask someone else to verify.

One verifier caught a claim in a commit message: a motion filter registers 3 cm strokes in a steady hand. The test behind it ran one random seed. The verifier ran forty, and the stroke read inside the claimed range in 19 of 80 strokes. The code stayed. The claim went.

Every reject names its failure mode from a published list of how multi-agent systems fail ([Cemri and colleagues](https://arxiv.org/abs/2503.13657)), and a weekly report counts them. The goal is that the most common mode gets rarer.

The verifier is another session, usually on the same model as the builder. A different model is what I want next, because a model shares its own blind spots.

## Where the rules came from

Every rule in my publishing guide came from something that went wrong. A link to a private repo went live and answered 404. A post carried a date ahead of the clock, and the site builder drops those. A preview server was left running and took 109 to 276 percent of a CPU. Each one is now a rule with a check an agent runs before the push.

<div><a href="rules.svg"><img src="rules.svg" width="1100" height="960" loading="lazy" title="Diagram: what went wrong, and the rule. Tap for full size." alt="Diagram of four incidents and the rule each made: a private repo link that answered 404, so links are checked before a push; a post dated ahead of the clock; a preview server left running; a claim that held on one seed, so a verifier reruns claims"></a></div>

## Where it started

A folder of markdown files. Company rules. Project notes. Client context. A few prompts. Research results.

No architecture decision. No orchestration framework. Just the habit of writing things down in a way the AI could read back. That habit, scaled and formalized — structured skill files, self-evaluation loops, production signal ingestion — is the foundation of everything above.

The architecture wasn't designed. It emerged from doing the obvious thing consistently.

That folder is still the core. Around it grew the scripts that refuse.

A few steps from truly autonomous AI systems. Currently at: a folder of markdown files and enough discipline to not let the AI lie to itself.
