---
title: "Building Multi-Agent AI That Gets Better Over Time"
date: 2026-09-14
description: "Multi-agent AI that learns from its slips: goals it is reminded of, hard gates it cannot skip, checks in another session, and how far I am from self-driving."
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

It was just after midnight when one of my agents finished a job the way it had been taught to: it left a note on a pull request saying the post was published. Eight seconds later it left the same note again. Both went out under the wrong account. Not mine. The one I use for work.

Nothing broke. Two small comments on a public page. But a comment is public, and the account that signed it is not the one I want to be seen under here.

The first came from a command meant to close the pull request. It posted its comment, then failed to close the request for lack of permission. The agent tried another way, and that posted the same comment again.

I wrote the rule down that night: every action on GitHub uses my own identity, and that command-line tool stays out of it. Then I looked at what else would have caught it. Pushes were covered. A script now refuses any commit that is not signed with my key and my address, and the commits to this blog had been fine. But the comments never went through a push. They went through that tool, and between an agent and that tool stands one sentence in a guide.

I keep coming back to that sentence. An agent can read a rule, agree with it, and break it anyway. The rest of this post is what a team of agents has taught me about the difference between a rule and a gate, and how far that leaves me from what I want: a system that learns from its slips and gets better without me.

The slip is small. The problem behind it is old, and I was not the first to meet it.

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

## Where it started

A folder of markdown files. Company rules. Project notes. Client context. A few prompts. Research results.

No architecture decision. No orchestration framework. Just the habit of writing things down in a way the AI could read back. That habit, scaled and formalized — structured skill files, self-evaluation loops, production signal ingestion — is the foundation of everything above.

The architecture wasn't designed. It emerged from doing the obvious thing consistently.

That folder is still the core. Around it grew the scripts that refuse.

## Writing down what I want

The first thing I tried was the oldest management trick there is: write down what you want. Every goal in my team's folder is one file. The outcome in a sentence, a few done-when lines I can check, what is out of scope, who owns it. This blog project is one of them: each key result counts posts, with a line under it that says what is true now and where that was measured. A few goals are standing ones, never done, only measured again.

Agents need this more than people do, and they need it again every time. A model that has read a goal still drifts toward whatever is in front of it. So the goal travels with the work. Every task an agent opens starts with its objective, in full, before the task itself. And nobody can close a goal on a hunch: the tool refuses to mark it done while a done-when line is open.

Even so, the goal gets confused with the work. An objective is a place I want to be: I run the service, start the lead, start the rest, and they talk. A task is a step toward it. An objective that turns into a task list is an easy mistake, for people and for models, and I had to write into the rules that an objective file tracks progress and nothing else. No logs. The service has the opposite blind spot. It lists tasks, so an objective with no live task is on no list at all. It is not stuck. It is invisible.

## Where it broke

I once asked for a bar beside each lead's name that showed how much the lead spent and how active it was. I said so more than once. What I got measured who had authored the accepted pieces. Leads never author anything, so it was green forever. The lead agent had tidied my request into something simpler and dropped the two measures I had named. The designer built from that version, the builders built the design, and the verifiers checked the build against the design, not against my words. Every gate passed a thing I never asked for.

The rules changed after that. A tidied version may not drop a requirement I stated. Every brief lists my requirements one per line, in my words. And a verifier rejects work that matches the spec but misses what I said.

A cleanup task once deleted more than it was meant to: two firmware images that no repo tracked. No backup was mounted. They were gone. Deleting without my yes was already a rule, and the rule had not stopped it. Cleanup briefs now name exact patterns and start with a dry run.

The blog taught me three more. A link to a private repo went live and answered 404. A post carried a date ahead of the clock, and the site builder drops those. A preview server was left running and used up to 276 percent of a processor, enough to break a gate for another agent. Each became a numbered rule, and each rule came after the incident.

<div><a href="rules.svg"><img src="rules.svg" width="1100" height="960" loading="lazy" title="Diagram: what went wrong, and the rule. Tap for full size." alt="Diagram of four incidents and the rule each made: a private repo link that answered 404, so links are checked before a push; a post dated ahead of the clock; a preview server left running; a claim that held on one seed, so a verifier reruns claims"></a></div>

Then I had a reviewer, in a session of its own, read the whole tool and tell me why work kept getting stuck and abandoned. The answer was not about code quality. It was the shape of the task list. A task ends at accepted, whether or not its code ever landed. In about three weeks the queue accepted some 2,300 tasks, and none of them carries a note that says landed. Landing is a second job, and nearly a quarter of those jobs, 29 of 126, were stopped because the main branch moved while they were being tested. The service never looks at a stopped task again.

The pile I had been complaining about turned out to be mostly bookkeeping. Of 745 branches, about nine in ten were already merged. Twenty-six were not evidenced as landed. But I had ordered four cleanups in 35 days, each by hand, because the rule that said remove the working folder when you land was a sentence.

## The turn: a structure the model cannot edit

What changed my mind was a smaller fact. A model can ignore a sentence. It cannot ignore a refused push.

There are two ways to steer, and I use both. Prompts, skills and examples are soft: they shape what the model wants to do. A structure is hard: it decides what can happen at all. Skill files fixed the memory. They did not fix the obedience, because a skill file is text.

<div><a href="steering.svg"><img src="steering.svg" width="1100" height="1180" loading="lazy" title="Diagram: soft steering and hard structure. Tap for full size." alt="Diagram of two ways to steer an AI agent: prompts, skills and examples are soft and shape what the model wants, but it can walk around them; hooks, lints, static checks, permissions, task states and locks are a hard structure that decides what reaches the push, the merge and the verdict"></a></div>

The hard parts of my setup are small and boring:

- A pre-push hook runs a script over every commit that is about to leave my machine. The push fails when a commit mentions my workspace paths, adds a binary file that is not on an allowlist, or is not signed with my key and my address. The script lives outside the repos, so an agent working in a repo cannot edit its own gate.
- On two of my repos the commit hook refuses a commit unless it is given the path of a verifier's report, and the report has to exist.
- A task cannot be claimed until the tasks it depends on are accepted, and the agent that did the work cannot give the verdict on it.
- A goal cannot be marked done while a done-when line is open.
- The lead's tool list names the folders it may read and write.

Not everything is hard, and the reviewer's audit made that plain. Workers and verifiers have no tool list at all. The rule that a verifier never edits what it checks is a sentence in a skill file, and the lock that keeps two heavy builds apart is a habit the agents keep. I trust those less than the push check. When a rule keeps getting broken, I don't want a louder sentence. I want a check.

## Another room to check in

The agent that builds never judges its own work. A verifier is another agent with its own session, its own context and its own report. Its first rule: a peer's all-green is a claim to check. It runs the command, reads the file, looks at the screen. Its verdict starts with one word on line one, accept, accept with fixes or reject, and the landing script reads only that word.

Before the work, my standing rules are in every agent's skills: single responsibility, dependency injection, SOLID where it is reasonable. After the work, every verdict on code says how many SOLID violations the change introduced. Remind first, then ask someone else to verify.

One verifier caught a claim in a commit message: a motion filter registers 3 cm strokes in a steady hand. The test behind it ran one random seed. The verifier ran forty, and the stroke read inside the claimed range in 19 of 80 strokes. The code stayed. The claim went.

Every reject names its failure mode from a published list of how multi-agent systems fail ([Cemri and colleagues](https://arxiv.org/abs/2503.13657)), and a weekly report counts them. The goal is that the most common mode gets rarer.

I said different model. Here is what is true: the builder and the verifier are separate sessions, and they usually run the same model. My leads run on a different one. A different model for the verifier is what I want next, because a model shares its own blind spots.

## How far is this from self-driving?

I wonder about that more than I should. The objective I wrote for the tool says it plainly: the team steers itself toward its objectives. A thought becomes work, work reaches a verdict, and the verdict leaves a lesson, without anyone nudging it along. It has five key results. None is at target. One of them, tasks that go from assignment to verdict with no nudge from a lead, has no measurement yet.

One number did move. The count of known SOLID violations in the code fell from 60 to 12 in four days. That is the loop the way I want it: a number, a line in every verdict that reports it, and the number going down.

Everything else I still do by hand. I am the router. Every post here waited for my yes, and by rule so do spending, public issues and flashing a board. The lessons become rules because I read an incident and say so. Measures are recorded, and five of the nine files that hold them were last written two weeks ago or more. I know of no measure that has started a change on its own.

<div><a href="loop.svg"><img src="loop.svg" width="1100" height="1230" loading="lazy" title="Diagram: the loop as it is, and the ideal. Tap for full size." alt="Diagram in six rows of how the loop works as it is beside the ideal: an outcome with a measure, agents that route, every role under limits, done meaning landed, lessons that become gates, and measures that propose changes"></a></div>

A few steps from truly autonomous AI systems. Currently at: a folder of markdown files and enough discipline to not let the AI lie to itself.
