---
title: "What an agent graph is: the code picks the next step"
date: 2026-12-25T00:02:00+02:00
draft: false
slug: agentic-coding-2-the-graph
description: "A graph moves the choice of what happens next from the model into code. What it is, the five common patterns, a bug fix drawn as a graph with working code, and when it breaks."
summary: "My article on Wi-Fi sensing with an ESP32-C5 went through a chain of tasks, each handled by a different AI agent: one wrote a new passage, one read the article with fresh eyes, one prepared the preview."
author: admin
categories:
 - Technology
tags:
 - AI
 - Agents
 - LLM
 - Agentic Coding
---

[← Part 1](/blog/agentic-coding-1-the-loop/) · Part 2 of 7 · [Part 3 →](/blog/agentic-coding-3-multi-agent/)

My article on Wi-Fi sensing with an ESP32-C5 went through a chain of tasks, each handled by a different AI agent: one wrote a new passage, one read the article with fresh eyes, one prepared the preview. Every task named the task before it, and the tool that hands out work would not let an agent take it until the earlier one was accepted. The fresh-eyes read was rejected once: its report said a file was already on the main branch, and a check with git showed it was not, so the file had to go. The work went back to the agent that had done it.

Once the chain was written, nothing asked a model what to do next. The order was written down: accepted moves on, rejected goes back.

## From a loop to a graph

[Part 1](/blog/agentic-coding-1-the-loop/) showed an agent as a model call in a loop: after every reply the model decides what happens next. A **graph** moves that choice into code.

Anthropic's "Building effective agents" draws the line this way: "Workflows are systems where LLMs and tools are orchestrated through predefined code paths. Agents, on the other hand, are systems where LLMs dynamically direct their own processes and tool usage" ([Anthropic, Dec 2024](https://www.anthropic.com/research/building-effective-agents)). A graph is the picture of a workflow.

It has two parts. A **node** is one step: an LLM call, or a tool run. An **edge** is an arrow to the next step, with a condition that the code evaluates: tests pass, tests fail, fewer than three tries.

The graph also carries a **state**: the values it passes from step to step, such as the task, the patch so far and how many tries are used.

<div><a href="loop-vs-graph.svg"><img src="loop-vs-graph.svg" width="880" height="640" loading="lazy" title="Diagram: in a loop the model picks the next step, in a graph the code does." alt="Two panels with the same shape, a decision point with three ways out. In the loop the model decides between tool A, tool B and an answer. In the graph the code decides: tests pass go to review, tests fail go back to edit."></a></div>

*In a loop the model picks the next step; in a graph the code does. The decision point is the same, only who decides changes. In a graph the model only fills in a step.*

## What you gain and what you give up

You gain four things.

- **Order you can predict.** You can read the graph and know which step can follow which.
- **Cycles with a limit.** A retry is an edge back, and the edge checks a count.
- **Checkpoints.** LangGraph, a library for agent graphs, saves the graph's state as checkpoints, so a run can "resume after an interruption" or "recover from a failure" ([LangGraph persistence](https://docs.langchain.com/oss/python/langgraph/persistence)).
- **A place to stop for a human.** A node can pause the graph and wait for input ([LangGraph interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts)).

You give up one thing: the model cannot take a path nobody drew. If the right next step is not an edge, it does not happen. Anthropic's advice is to find "the simplest solution possible, and only increasing complexity when needed", and it says that workflows "offer predictability and consistency for well-defined tasks" while agents are better when flexibility is needed.

## Five patterns

Anthropic names five common shapes of workflow. Each is a small graph:

<div><a href="workflow-patterns.svg"><img src="workflow-patterns.svg" width="880" height="660" loading="lazy" title="Diagram: the five workflow patterns, each a small graph." alt="Five small graphs. Prompt chaining: step, check, step, step in a line. Routing: one step, a check, two possible next steps. Parallelization: one step fans out to three steps that join again. Orchestrator-workers: one step hands pieces to three workers, drawn by a model at run time. Evaluator-optimizer: a step, a check, and an arrow back. Each has an example."></a></div>

*Each pattern is a small graph. The examples in the picture are mine, not Anthropic's.*

- **Prompt chaining:** each LLM call works on the output of the one before, with programmatic checks between them.
- **Routing:** classify the input, then send it to a specialised next step.
- **Parallelization:** run independent subtasks at once, or run the same task several times and vote, and combine the results in code.
- **Orchestrator-workers:** one LLM breaks the task down, hands the pieces to worker LLMs, and combines what they return. Here the graph is drawn at run time by a model, so it gives up some predictability.
- **Evaluator-optimizer:** one LLM call produces a result and another judges it, in a loop.

## The bug fix from part 1, as a graph

In part 1 a loop fixed a failing test: run the tests, read the file, edit, run the tests again. Here is the same job as a graph. It plans, edits, tests, and then the code decides: on a pass, go to review; on a fail, go back to edit, at most three times.

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

class State(TypedDict):
    task: str
    patch: str
    tests_passed: bool
    tries: int

def after_test(state):
    if state["tests_passed"]:
        return "review"
    if state["tries"] < 3:
        return "edit"
    return END                       # three tries used: stop; the caller reports the failure

graph = StateGraph(State)
graph.add_node("plan", plan)         # each node is a function you write;
graph.add_node("edit", edit)         # edit also adds 1 to state["tries"];
graph.add_node("test", test)         # plan, edit and review call a model, test runs the suite
graph.add_node("review", review)
graph.add_edge(START, "plan")
graph.add_edge("plan", "edit")
graph.add_edge("edit", "test")
graph.add_conditional_edges("test", after_test, ["review", "edit", END])
graph.add_edge("review", END)
app = graph.compile()
```

The edit node adds 1 to `tries` each time it runs; `after_test` reads it. The edges are plain code. `after_test` reads two fields of the state, and it never asks the model anything. The `test` node sets `tests_passed` from the test runner's result.

<div><a href="bugfix-graph.svg"><img src="bugfix-graph.svg" width="880" height="560" loading="lazy" title="Animation: a token walks the bug-fix graph twice." alt="The bug-fix graph: plan, edit, test. A pass goes to review and done. A fail with fewer than three tries goes back to edit. A fail with three tries used leaves the cycle and stops to tell a human. In the animation a token walks it twice: first the tests pass on the second try, then they never pass, the counter reaches three and the token takes the exit."></a></div>

*Every cycle has an exit the code checks. The token walks the graph twice: tests that pass on the second try, then tests that never pass.*

The one cycle is test back to edit, and the count that the edge checks is what makes it finite. `END` stops the graph. Something outside it, the program that started the run, tells a person that it failed.

My agent ran the code above against stub nodes (plain functions that stand in for the model and the test suite) in LangGraph 1.3.6, the version [released on 22 December 2026](https://pypi.org/project/langgraph/#history). The animation shows the two runs it got: tests passing on the second try, and tests never passing, which ended the graph after three edits with the tests still failing. The graph was not run against a real model.

## When it breaks

**Edges that depend on parsing free text.** An edge reads a value. If that value comes from picking words out of the model's sentence, a reworded answer breaks the edge. Have the model fill in a schema (a fixed form, such as a JSON object with named fields, instead of free sentences), or have a tool produce the value. OpenAI's documentation separates the two cases: JSON mode and Structured Outputs both produce valid JSON, "only Structured Outputs ensure schema adherence" ([OpenAI, Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs)).

**Cycles with no exit.** A cycle whose condition never becomes true runs until something outside stops it. LangGraph has a limit for this, and describes the error as a graph that "reached the maximum number of steps before hitting a stop condition" ([LangGraph docs](https://docs.langchain.com/oss/python/langgraph/errors/GRAPH_RECURSION_LIMIT)). A limit like that is the last line of defence. The count the edge checks is the real limit.

**Graphs nobody can read.** In my experience, every node and edge you add is something you must reason about and test. That is the cost side of the advice to use "the simplest solution possible". A graph with fifty nodes that nobody can hold in their head has lost the one thing it was for, which is predictability.

## Who got here first

<div><a href="who-first.svg"><img src="who-first.svg" width="880" height="700" loading="lazy" title="Timeline: seven ideas from 1987 to 2024, each added a piece to the agent graph." alt="A timeline of seven rows. 1987, Harel: states inside states. 1999, Workflow Patterns: choice, loop, split. 2023, ReWOO: plan every call first. 2023, LLMCompiler: independent calls at once. 2023, HuggingGPT: a model routes the task. 2023, DSPy: a pipeline written as a program. 2024, LangGraph: nodes, edges, state. The rows appear one after another."></a></div>

*The graph in this post gained its parts one at a time, from state machines in 1987 to a library in 2024. The sources:*

- **Harel's statecharts** (1987): state machines with nested and parallel states, the lineage of "edges are conditions the code evaluates" ([Harel 1987, the paper](https://doi.org/10.1016/0167-6423(87)90035-9)).
- **The Workflow Patterns catalogue** (van der Aalst, ter Hofstede and colleagues, from 1999): names control-flow patterns such as sequence, choice, loop and parallel split, which agent graphs re-use ([workflowpatterns.com](http://www.workflowpatterns.com/)).
- **ReWOO** (Xu et al. 2023): plan all the tool calls first, then run them, so the model is not re-read after every observation ([arXiv 2305.18323](https://arxiv.org/abs/2305.18323)).
- **LLMCompiler** (Kim et al. 2023): turn a request into a graph of function calls and run the independent ones in parallel ([arXiv 2312.04511](https://arxiv.org/abs/2312.04511)).
- **HuggingGPT** (Shen et al. 2023): a model acts as the router, planning the task and choosing specialist models for each step ([arXiv 2303.17580](https://arxiv.org/abs/2303.17580)).
- **DSPy** (Khattab et al. 2023): writes a model pipeline as a program, "text transformation graphs" whose steps an optimiser can tune ([arXiv 2310.03714](https://arxiv.org/abs/2310.03714)).
- **LangGraph** (first release January 2024, [PyPI history](https://pypi.org/project/langgraph/#history)): a library for agents as graphs, with nodes, conditional edges, state and checkpoints ([LangGraph docs](https://langchain-ai.github.io/langgraph/), [LangGraph repo](https://github.com/langchain-ai/langgraph)).

A contrast, so the word "graph" does not mislead: Tree of Thoughts ([arXiv 2305.10601](https://arxiv.org/abs/2305.10601)) and Graph of Thoughts ([arXiv 2308.09687](https://arxiv.org/abs/2308.09687)) are graphs over a model's reasoning steps, which is a different thing from a graph of control flow. The graph in this post is the second kind.

## What to take away

- A graph moves the next-step choice from the model into code. Nodes are model calls or tools, and edges are conditions the code evaluates.
- Use a graph when you can draw the steps in advance. Use a loop when you cannot. Start with the simpler one that fits.
- Put a count on every cycle, and let the graph stop and report when it is used up.
- Feed edges from tools or from schemas; parsing the model's prose breaks them.
- A graph can still have a model inside every node. The next part is about several agents working together.

[← Part 1](/blog/agentic-coding-1-the-loop/) · Part 2 of 7 · [Part 3 →](/blog/agentic-coding-3-multi-agent/)
