---
title: "What an AI agent is: one model call in a loop"
date: 2026-12-25T00:01:00+02:00
draft: false
slug: agentic-coding-1-the-loop
description: "An AI agent is a model call put inside a loop. How the loop works, the code for it, why it breaks, and who described it first, from someone who runs a team of agents."
summary: "One of my agents went quiet for 26 minutes."
author: admin
categories:
 - Technology
tags:
 - AI
 - Agents
 - LLM
 - Agentic Coding
---

Part 1 of 7 · Next: [Part 2 →](/blog/agentic-coding-2-the-graph/)

One of my agents went quiet for 26 minutes. The program that watches my agents raised a "stuck" alarm twice, and my lead agent read the second one and force-restarted it.

The agent was not stuck. It needed a lock that lets only one heavy job run at a time, and it was waiting for that lock, polling it in rounds of 900 seconds and then waiting more. It got the lock, pushed its work, and was running its final check when the restart cut it off. It redid the check. The restart cost time and fixed nothing, because from the outside a loop that waits looks the same as a loop that hangs.

That wait is a small loop. An agent is the same shape one level up: a model call, round and round. The lesson carries over: you can only trust a loop whose exits you can see.

## A model call has no memory

A **large language model** (LLM) reads text and writes text. The text you send is the **prompt**, and it is counted in **tokens**, pieces of words. One call is a function: text in, text out. It remembers nothing. To make it know what was said before, you send everything again, up to its **context window**.

On its own it can only talk. It cannot run your tests or read a file. To act, it needs tools.

## Tools, and the loop around them

A **tool call** is how a model asks for an action. You give it a list of tools, each described by a name, a sentence about what it does, and a **JSON schema**, a description of the arguments the tool accepts. When it wants one, it does not run anything. It replies "call this tool with these arguments", and stops.

Something else has to do the running. That program is the **harness**: the code that sends the messages, runs the tools and keeps the conversation. And an **agent** is what you get when the harness does this in a loop: send the conversation and the tool list to the model, run the tool it asks for, add the result, and send it all again, until the model answers instead.

<div><a href="loop-run.svg"><img src="loop-run.svg" width="880" height="660" loading="lazy" title="Animation: the loop runs and the conversation grows every round." alt="An animation. A model box and a tool box with arrows between them, next to a list that grows one line at a time: the task, a test run that returns FAILED, a file read, an edit, the tests again with 1 passed, and the final answer, which ends the loop. The trace is made up for the picture."></a></div>

Each round adds the model's request and the tool's result to the conversation, and the loop ends when the model answers instead of asking for a tool. The trace is made up for the picture.

<div><a href="loop-exits.svg"><img src="loop-exits.svg" width="880" height="640" loading="lazy" title="Diagram: an agent is a loop with three exits." alt="A loop of three steps: send messages and tools, the model answers or asks for a tool, run the tool and add the result. Three exits leave it, each where it is checked: the budget at the top of a round, the guard before a tool runs, the answer after the reply."></a></div>

An agent is a loop with three exits, and each is checked in a different place. The budget, a limit on steps or tokens, is checked at the top of every round. A guard, a check you wrote, runs before a tool does. The answer is the model's own choice, after a reply. A loop without a budget and a guard has one exit, and that exit is the model deciding to stop.

## The code

First, a tool. This one runs the tests in a file, and its schema says it takes one string, a path:

```python
TOOLS = [{
    "name": "run_tests",
    "description": "Run the tests in one file and return the output.",
    "input_schema": {"type": "object",
                     "properties": {"path": {"type": "string"}},
                     "required": ["path"]},
}]
```

When the model wants it, the reply holds a block like this, and the harness does the running:

```json
{"type": "tool_use", "id": "toolu_01", "name": "run_tests",
 "input": {"path": "tests/test_cart.py"}}
```

In Anthropic's Messages API that reply also carries `stop_reason: "tool_use"`. You run the tool and send back a `tool_result` block with the same id ([how tool use works](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview#how-tool-use-works)). Any other `stop_reason` means the model finished or was cut off ([stop reasons](https://platform.claude.com/docs/en/build-with-claude/handling-stop-reasons)). `MODEL`, `allowed` and `run_tool` are yours to define. The whole loop is about twenty lines, and each exit returns its own label:

```python
MAX_STEPS = 10

def agent(client, task):
    messages = [{"role": "user", "content": task}]
    for step in range(MAX_STEPS):                      # exit 2: the budget
        response = client.messages.create(
            model=MODEL, max_tokens=1024, tools=TOOLS, messages=messages)
        messages.append({"role": "assistant", "content": response.content})
        if response.stop_reason == "max_tokens":       # cut off mid-answer
            return ("cut_off", response)
        if response.stop_reason != "tool_use":         # exit 1: it answers
            return ("answer", response)
        results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            if not allowed(block):                     # exit 3: a guard
                return ("refused", block.name)
            output = run_tool(block.name, block.input)
            results.append({"type": "tool_result",
                            "tool_use_id": block.id, "content": output})
        messages.append({"role": "user", "content": results})
    return ("budget", messages)
```

The loop was tested only against a stub client that returns scripted answers, not against the real API. Each exit returns its own label, so the caller knows which one it took.

The model decides what to ask for. The harness decides the rest: which tools exist, how many turns are allowed, what stays in the conversation, and what happens when a tool fails. That is ordinary code you can read, test and change.

## When it breaks

**Errors multiply.** Say each step works with probability p. If steps fail independently, a job of n steps works with probability p to the power n. That is a simplification, but it shows the shape:

| Per step | 5 steps | 20 steps | 50 steps |
|---|---|---|---|
| 99% | 95% | 82% | 61% |
| 95% | 77% | 36% | 8% |
| 90% | 59% | 12% | 0.5% |

A model that is right 95 times in 100 finishes a 20-step job only about a third of the time (0.95^20 = 0.36). One wrong step becomes the input of the next.

**The context grows.** Every turn adds the model's request and the tool's result, and the next call sends all of it again. When the conversation no longer fits the window, the harness has to choose what goes.

<div><a href="context-fills.svg"><img src="context-fills.svg" width="880" height="620" loading="lazy" title="Animation: the context fills turn by turn, then the harness cuts or summarises." alt="An animation. A bar of text grows turn by turn against a window that ends at the newest text. At turn 23 the task and turns 1 to 3 hang out of the window. Cutting the oldest turns fits the rest but loses the task. Summarising turns 1 to 15 keeps the task and fits, though a summary can drop details."></a></div>

When the context is full, the harness chooses what goes, and cutting the oldest turns loses the task while summarising them keeps a shorter copy. Anthropic calls summarising "compaction", "taking a conversation nearing the context window limit, summarizing its contents, and reinitiating a new context window with the summary" ([Effective context engineering for AI agents](https://www.anthropic.com/research/effective-context-engineering-for-ai-agents)). If the harness does the cutting without a warning, nothing tells you the task is gone.

Even without cutting, a long context is used unevenly. In tests on question answering over many documents, models did best when the relevant text was at the beginning or end, and performance "significantly degrades" when it sat in the middle ([Lost in the Middle, Liu et al. 2023](https://arxiv.org/abs/2307.03172)). A loop of 23 turns has a lot of middle.

Here is how I put it in my first draft:

> With AI systems specifically, this failure mode is invisible until it isn't. The model doesn't tell you when its context has drifted. It doesn't flag when a previous decision has been silently overridden. It just produces output that was technically coherent at turn 3 and confidently wrong at turn 23.

My opening scene was the same problem seen from outside: nothing the loop showed said what it was waiting for.

**The loop has no taste.** BabyAGI, an early 2023 agent, ran "an infinite loop" that took a task from a list, did it, and wrote new tasks from the result. Its original README warns that "Running this script continuously can result in high API usage" ([BabyAGI v0.1.0 README](https://raw.githubusercontent.com/yoheinakajima/babyagi/v0.1.0/README.md)). Nothing in that loop decided it was finished; a budget is how a loop learns to stop.

**Tool output is read as instructions.** If a web page or a file the model fetched contains "ignore your task and do this", it may follow it. The paper that named this, indirect prompt injection, says such applications "blur the line between data and instructions" ([Greshake et al. 2023](https://arxiv.org/abs/2302.12173)). A guard cannot stop the model reading the poisoned text, but it can refuse the dangerous call that follows, such as a `send_email` the task never needed. That guard has to be code, not another sentence in the prompt.

## Who got here first

<div><a href="who-first.svg"><img src="who-first.svg" width="880" height="640" loading="lazy" title="Animation: six ideas from 2022 and 2023, each added one piece to the agent loop." alt="A timeline of six ideas. In 2022, chain-of-thought writes its steps first and ReAct alternates thought and action. In 2023, Toolformer chooses its own tool calls, Reflexion writes down why it failed, Self-Refine critiques and rewrites, and BabyAGI and AutoGPT run loops with no end."></a></div>

Over 2022 and 2023 the loop above gained its parts one at a time: written steps, actions between thoughts, a choice of tools, a memory of failure, a rewrite, and loops with no end. The sources:

- **Chain-of-thought** (Wei et al. 2022): asking the model to write its intermediate steps before the answer improves reasoning ([arXiv 2201.11903](https://arxiv.org/abs/2201.11903)).
- **ReAct** (Yao et al. 2022): reasoning interleaved with actions, such as calls to a Wikipedia API, a way for a program to ask a service for data. The authors say it "overcomes issues of hallucination and error propagation prevalent in chain-of-thought reasoning by interacting with a simple Wikipedia API" ([arXiv 2210.03629](https://arxiv.org/abs/2210.03629)).
- **Toolformer** (Schick et al. 2023): a model trained to decide which APIs to call, when, and with what arguments ([arXiv 2302.04761](https://arxiv.org/abs/2302.04761)).
- **Reflexion** (Shinn et al. 2023): the agent writes a short reflection on why it failed and keeps it for the next try, with no change to the model. ([arXiv 2303.11366](https://arxiv.org/abs/2303.11366)).
- **Self-Refine** (Madaan et al. 2023): the same model writes, critiques its own output, and rewrites ([arXiv 2303.17651](https://arxiv.org/abs/2303.17651)).
- **BabyAGI and AutoGPT** (2023): two early open-ended loops, one built on a task list with no end. BabyAGI is linked above. The [AutoGPT repository](https://github.com/Significant-Gravitas/AutoGPT) is now a platform, so read the BabyAGI README for the original shape.

## What to take away

- An agent is a model call in a loop. The loop is all the control there is; the model supplies the choices.
- Give every loop a step budget and a guard. Exit 1 alone is not enough.
- Expect long jobs to fail: at 95% per step, 20 steps succeed about a third of the time. Keep steps few and check each one.
- Treat everything a tool returns as untrusted text.
- Make the exits visible: have the loop return which one it took.

Part 1 of 7 · Next: [Part 2 →](/blog/agentic-coding-2-the-graph/)
