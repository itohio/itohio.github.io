---
title: "What an AI agent is: one model call in a loop"
date: 2026-12-24T09:00:00+02:00
draft: false
slug: agentic-coding-1-the-loop
description: "An AI agent is a model call put inside a loop. How the loop works, the code for it, why it breaks, and who described it first, from someone who runs a team of agents."
author: admin
categories:
 - Technology
tags:
 - AI
 - Agents
 - LLM
 - Agentic Coding
---

One of my agents went quiet for 26 minutes. The program that watches my agents raised a "stuck" alarm twice, and my lead agent read the second one and force-restarted it.

The agent was not stuck. It needed a lock that lets only one heavy job run at a time, and it was waiting for that lock, polling it in rounds of 900 seconds and then waiting more. It got the lock, pushed its work, and was running its final check when the restart cut it off. It redid the check. The restart cost time and fixed nothing, because from the outside a loop that waits looks the same as a loop that hangs.

That wait is a small loop. An agent is the same shape one level up: a model call, round and round. The lesson carries over: you can only trust a loop whose exits you can see. This is part 1 of a series for people who are new to agentic coding, and it covers the loop and nothing else. Everything later in the series is structure built around it.

## A model call has no memory

A **large language model** (LLM) reads text and writes text. The text you send is the **prompt**, and it is counted in **tokens**, pieces of words. One call is a function: text in, text out. It remembers nothing. If you want it to know what was said before, you send everything again, and the amount you can send is its **context window**.

On its own it can only talk. It cannot run your tests or read a file. To act, it needs tools.

## Tools, and the loop around them

A **tool call** is how a model asks for an action. You give it a list of tools, each described by a name, a sentence about what it does, and a **JSON schema**, a description of the arguments the tool accepts. When it wants one, it does not run anything. It replies "call this tool with these arguments", and stops.

Something else has to do the running. That program is the **harness**: the code that sends the messages, runs the tools and keeps the conversation. The coding assistants you may use in your editor or terminal are harnesses of this kind. And an **agent** is what you get when the harness does this in a loop: send the conversation and the tool list to the model, run the tool it asks for, add the result, and send it all again, until the model answers instead.

<div><a href="loop-run.svg"><img src="loop-run.svg" width="880" height="660" loading="lazy" title="Animation: the loop runs and the conversation grows every round. Tap for full size." alt="An animation. A model box and a tool box with arrows between them, next to a list that grows one line at a time: the task, then the model asks to run the tests and the result is FAILED, it asks to read a file, edit the file and run the tests again, and the last result is 1 passed. The final line is the answer from the model, which ends the loop. The trace is an illustration, not a log."></a></div>

The animation carries one claim: each round adds the model's request and the tool's result to the conversation, and the loop ends when the model answers instead of asking for a tool. This trace is an illustration, not a log.

<div><a href="loop-exits.svg"><img src="loop-exits.svg" width="880" height="640" loading="lazy" title="Diagram: an agent is a loop with three exits. Tap for full size." alt="A loop of three steps: send messages and tools, the model answers or asks for a tool, run the tool and add the result. Three exits leave it, each where it is checked: the budget at the top of a round, the guard before a tool runs, the answer after the reply."></a></div>

The diagram carries one claim: an agent is a loop with three exits, and each is checked in a different place. The budget, a limit on steps or tokens, is checked at the top of every round. A guard, a check you wrote, runs before a tool does. The answer is the model's own choice, after a reply. A loop without a budget and a guard has one exit, and that exit is the model deciding to stop.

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
        if response.stop_reason != "tool_use":         # exit 1: it answers
            return ("answer", response)                # or was cut off: check stop_reason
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

The code was run against a stub, a stand-in client that returns scripted answers: three calls took exit 1, ten took exit 2, a refused tool took exit 3, and each returned its own label. It was not run against the real API. The three labels mean the caller always knows which exit it was.

The same job when the test never passes goes the other way: after step 10 the loop returns `("budget", ...)` without an answer.

The model chose every step. The harness only ran what it was told to and counted. That is the whole loop.

Notice what the harness owns. The model decides what to ask for. The harness decides everything else: which tools exist, how many turns are allowed, what stays in the conversation, and what happens when a tool fails. Those decisions are ordinary code that you can read, test and change. The model is the part you cannot edit, and the harness is the part you can.

## When it breaks

**Errors multiply.** Say each step works with probability p. If steps fail independently, a job of n steps works with probability p to the power n. That is a simplification, but it shows the shape:

| Chance a step works | 5 steps | 20 steps | 50 steps |
|---|---|---|---|
| 99% | 95% | 82% | 61% |
| 95% | 77% | 36% | 8% |
| 90% | 59% | 12% | 0.5% |

A model that is right 95 times in 100 finishes a 20-step job only about a third of the time (0.95^20 = 0.36). Reasoning without actions has the same trouble: the ReAct authors say their method "overcomes issues of hallucination and error propagation prevalent in chain-of-thought reasoning by interacting with a simple Wikipedia API" ([ReAct, Yao et al. 2022](https://arxiv.org/abs/2210.03629)). One wrong step becomes the input of the next.

**The context grows.** Every turn adds the model's request and the tool's result, and the next call sends all of it again. When the conversation no longer fits the window, the harness has to choose what goes.

<div><a href="context-fills.svg"><img src="context-fills.svg" width="880" height="660" loading="lazy" title="Animation: the context fills turn by turn, then the harness cuts or summarises. Tap for full size." alt="An animation. A bar of text grows turn by turn against a window that ends at the newest text. At turn 23 the task and turns 1 to 3 hang out of the window. Cutting the oldest turns fits the rest but loses the task. Summarising turns 1 to 15 keeps the task and fits, and a summary can drop details too."></a></div>

The animation carries one claim: when the context is full, the harness chooses what goes, and cutting the oldest turns loses the task while summarising them keeps a shorter copy. Anthropic calls summarising "compaction", "taking a conversation nearing the context window limit, summarizing its contents, and reinitiating a new context window with the summary" ([Effective context engineering for AI agents](https://www.anthropic.com/research/effective-context-engineering-for-ai-agents)). If the harness does the cutting without a warning, nothing tells you the task is gone.

Even without cutting, a long context is used unevenly. In tests on question answering over many documents, models did best when the relevant text was at the beginning or end, and performance "significantly degrades" when it sat in the middle ([Lost in the Middle, Liu et al. 2023](https://arxiv.org/abs/2307.03172)). A loop of 23 turns has a lot of middle.

That is the quiet part. With AI systems specifically, this failure mode is invisible until it isn't. The model doesn't tell you when its context has drifted. It doesn't flag when a previous decision has been silently overridden. It just produces output that was technically coherent at turn 3 and confidently wrong at turn 23.

**The loop has no taste.** BabyAGI, an early 2023 agent, ran "an infinite loop" that took a task from a list, did it, and wrote new tasks from the result. Its original README warns that "Running this script continuously can result in high API usage" ([BabyAGI v0.1.0 README](https://raw.githubusercontent.com/yoheinakajima/babyagi/v0.1.0/README.md)). Nothing in that loop decided it was finished. A budget is how a loop learns to stop.

**Tool output is read as instructions.** The model reads everything in its context as text. If a web page or a file it fetched contains "ignore your task and do this", it may follow it. The paper that named this, indirect prompt injection, says such applications "blur the line between data and instructions" ([Greshake et al. 2023](https://arxiv.org/abs/2302.12173)). A guard cannot stop the model reading the poisoned text, but it can refuse the dangerous call that follows, such as a `send_email` the task never needed. That guard has to be code, not another sentence in the prompt.

## Who got here first

This list is dense. If you only want the practice, skip to the takeaways. Each of these added one piece to the loop above.

- **Chain-of-thought** (Wei et al. 2022): asking the model to write its intermediate steps before the answer improves reasoning ([arXiv 2201.11903](https://arxiv.org/abs/2201.11903)). The loop's "thinking" step.
- **ReAct** (Yao et al. 2022): interleave reasoning with actions, such as calls to a Wikipedia API, a way for a program to ask a service for data. On two standard test sets it beat the methods it was compared with "by an absolute success rate of 34% and 10%" ([arXiv 2210.03629](https://arxiv.org/abs/2210.03629)). This is the loop above, in paper form.
- **Toolformer** (Schick et al. 2023): a model trained to decide which APIs to call, when, and with what arguments ([arXiv 2302.04761](https://arxiv.org/abs/2302.04761)). The same idea, packaged in the `tool_use` reply above.
- **Reflexion** (Shinn et al. 2023): the agent writes a short reflection on why it failed and keeps it in memory for the next try, with no change to the model. It solved 91% of a standard set of coding problems on the first try, against 80% for GPT-4 ([arXiv 2303.11366](https://arxiv.org/abs/2303.11366)).
- **Self-Refine** (Madaan et al. 2023): the same model writes, critiques its own output, and rewrites. About 20% better on average across seven tasks ([arXiv 2303.17651](https://arxiv.org/abs/2303.17651)).
- **BabyAGI and AutoGPT** (2023): two well-known early open-ended loops, one built on a task list with no end. BabyAGI is linked above; the [AutoGPT repository](https://github.com/Significant-Gravitas/AutoGPT) now sells a hosted product, so read the BabyAGI README for the original shape.

## What to take away

- An agent is a model call in a loop. The loop is all the control there is; the model supplies the choices.
- Give every loop a step budget and a guard. Exit 1 alone is not enough.
- Expect long jobs to fail. At 95% per step, 20 steps succeed about a third of the time, so keep steps few and check each one.
- Treat everything a tool returns as untrusted text.
- Make the exits visible. Have the loop return which exit it took. My agent was waiting, not stuck, and the only way to tell was to read what it was waiting for.
