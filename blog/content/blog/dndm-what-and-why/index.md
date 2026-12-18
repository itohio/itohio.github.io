---
title: "DNDM: what it is and where it came from"
date: 2026-12-18T03:00:00+02:00
draft: false
slug: dndm-what-and-why
description: "DNDM is Decentralized Named Data Messaging in Go, built for robots: where the idea came from and four eras of its code, from a Python first try to named data."
thumbnail: "thumbnail.png"
author: admin
categories:
 - Technology
 - Robotics
tags:
 - DNDM
 - Go
 - Robotics
 - Networking
 - Pub/Sub
 - Named Data Networking
---

DNDM stands for Decentralized Named Data Messaging. It is a Go library, a framework for seamless decentralised, distributed and modular architectures, primarily for robotic applications. It is inspired by LibP2P, Named Data Networks, Pub/Sub architectures and ROS. The code is on GitHub: [itohio/dndm](https://github.com/itohio/dndm). This post is its story in four eras, told from the commit log and from my own account of it.

<div><a href="timeline.svg"><img src="timeline.svg" width="1100" height="430" loading="lazy" title="Diagram: DNDM in four eras. Tap for full size." alt="Timeline diagram of the DNDM repository, drawn from the commit log. A Python first iteration is outside the repository. The Go draft ran from April 2024 with 57 commits, then there are no commits until November 2025, then 8 commits, then 45 commits in November 2026, and 11 more in December 2026."></a></div>

*Diagram: the eras on a timeline. Drawn from the commit log, not a capture. Tap for full size.*

## Where it came from

DNDM was inspired by work on distributed, decentralised, autonomous routing protocols, mainly the data mesh part that I found during research, and by named data networks. Distributed networks and autonomous routing interest me a great deal, so I tried to build a named-data-network variant of my own. I had been working on one for my autonomous robot anyway, even before the data mesh material, and DNDM is that attempt.

The README says the same in its own words, and it has said it from its first draft: the inspiration comes from LibP2P, Named Data Networks, general Pub/Sub architectures and ROS. Today's README puts it in one line, and adds that the main purpose is a framework for seamless decentralised, distributed and modular architectures, primarily for robotic applications.

## Era 1: a Python first iteration

The first iteration was in Python. It worked very well, but slowly. That code is not in the repository: the repository's first code commit, [a437b49](https://github.com/itohio/dndm/commit/a437b49134fc649bc3de5fa689731b91d10835ec) on 2024-04-08, is already Go, so the Python version has no commits here and I link nothing for it.

After that I ported it to Go. The port is not in the history either: the code in the repository is Go from its first code commit, and the log cannot say when the port happened.

## Era 2: the first Go draft, April 2024

The repository begins on 2024-04-07 with [31aef64](https://github.com/itohio/dndm/commit/31aef64dacf3585f3022f6d501f05728948fba76), an "Initial commit" that holds a .gitignore, a licence and a one-line README, and no code. The next day, [a437b49](https://github.com/itohio/dndm/commit/a437b49134fc649bc3de5fa689731b91d10835ec) adds the first code: `dndm.go` with 170 lines, `options.go` and `proto/message.proto` with 75 lines. Its README already names the four inspirations, and it describes the scope of that version: efficient delivery within the same process, between processes over sockets, and on a LAN over UDP and TCP.

Later commits of the draft add:

- [837e0d9](https://github.com/itohio/dndm/commit/837e0d923c212e03c9bde6a29f936ca63dc47377), 2024-04-14, a mesh implementation draft;
- [5eef593](https://github.com/itohio/dndm/commit/5eef593d6661c707ac7d8df0daecefefa81a0634), 2024-04-23, reverse intent and interest;
- [39e3c0c](https://github.com/itohio/dndm/commit/39e3c0c00c74059f4eb01a876df60c7aaa8b7936), 2024-04-30, registering an endpoint, and filtering interests and intents;
- [0e90479](https://github.com/itohio/dndm/commit/0e9047931b65061334612dfe5bf1e93f2a54dcfa) and [d6261ae](https://github.com/itohio/dndm/commit/d6261ae5f8207bf07c9275a50834620558a8bfc3), 2024-05-02, hashed routes, and then peer-route matching;
- [b2ac875](https://github.com/itohio/dndm/commit/b2ac8756956258373c6273d592cd5e49e4fc28d5), 2024-05-02, a mesh that aggregates a remote peer.

The last commit of the era, [84e2623](https://github.com/itohio/dndm/commit/84e262306f34d7b8bce942008cd6025351da751f), is on 2024-05-02, a one-line fix. In all, the first era holds 57 commits.

## Eighteen months with no commits here

There are no commits in this repository between 2024-05-02 and 2025-11-02. That says nothing about what I worked on in the meantime, only that the repository did not change.

## Era 3: November 2025

The third era is short: 8 commits between 2025-11-02 and 2025-11-15. It starts with [de5c655](https://github.com/itohio/dndm/commit/de5c6554fa830d9727d1863b6fb6c5f2d8334a39), "add: cursor analysis.", and goes on with [382ea93](https://github.com/itohio/dndm/commit/382ea93fb5c4c05d48e67b6a1d1e24c6f8b13c89) on 2025-11-10, a bus abstraction and a roadmap with examples, in which the examples `dnbus_direct` and `dnbus_module` are renamed `bus_direct` and `bus_module`. It ends with [c7b5b61](https://github.com/itohio/dndm/commit/c7b5b61f79ea07d3359d8963ac81b967e3e544ec) on 2025-11-15, "fix: versions."

## Era 4: November 2026

The fourth era is the busiest, 45 commits in a week: 37 on 2026-11-09, 6 on 2026-11-10 and 2 on 2026-11-15. It starts with [5e2532a](https://github.com/itohio/dndm/commit/5e2532a9dfbf3c3f306d1dd4cd6cbc45c39648ae), on 2026-11-09, which makes the codec read whole frames with a cap on the body, so that malformed input is reported as a bad frame. No commit in the era has an author date of 2026-11-08.

What the log shows in that week:

- research notes on how named data networks deliver data and authenticate it, in [c2d37cd](https://github.com/itohio/dndm/commit/c2d37cdcaf41bde1556c7212e5b8b4a014a199ed);
- a link protocol file, nanopb options and a zero-allocation protowire DATA codec, in [9b0c4d0](https://github.com/itohio/dndm/commit/9b0c4d0099c03afdf8fb52ab835da0deff7adc53);
- a link-context core, with a link that waits for Hello, route ids per session with a quarantine, and a cap on the table, in [28272a9](https://github.com/itohio/dndm/commit/28272a917d21c1a71a999cb5515bd94432154e91);
- mesh fixes: connection generations, refusing closed connections and a tie-break for simultaneous dials in [c902a3f](https://github.com/itohio/dndm/commit/c902a3f5800f271965de50246372fefde80be00b), and a forwarder that stops on a closed channel in [52bb468](https://github.com/itohio/dndm/commit/52bb468d424c2ac9939b318cf1650342533335b1).

The era ends on 2026-11-15 with [adf255a](https://github.com/itohio/dndm/commit/adf255a29b34d90e63d4687223ae9522ef158333), a documentation commit.

After the port I redesigned DNDM with named data network ideas in mind. I wanted to fold it into EasyRobot, but decided a separate library was best. The log does not mark which commits are that redesign, and I do not draw that line here.

## And since

The last two days of the log, 2026-12-17 and 2026-12-18, hold 11 more commits, from [b4652ed](https://github.com/itohio/dndm/commit/b4652ed72599acc2c99850a9f8c1c7deef8581b8) to [2262b05](https://github.com/itohio/dndm/commit/2262b0536b64d444d48ddd36655aff320c0dc1b4). They are about opt-ins and the wire: the route hasher is handed in, with the SHA-1 and FNV hashers as opt-in adapters ([05a8152](https://github.com/itohio/dndm/commit/05a81521f8f5c2cf9e1c9602c6d7716d6b1b6de2)); logging is an opt-in `dndm.Logger`, a no-op by default ([019b651](https://github.com/itohio/dndm/commit/019b651871d4d87a23ca22a5c5570eb173e3183e)), and a test makes sure library packages do not link `log/slog` ([e95a6d8](https://github.com/itohio/dndm/commit/e95a6d82f332eda44c5f48b220fed911c21438dd)); the codec resynchronises on the preamble after a bad byte instead of closing the stream ([d4f96ce](https://github.com/itohio/dndm/commit/d4f96cea442660487ff4eb4ace62067192e87bcb)); and each registration is renewed at half its time to live, so that idle routes do not expire ([575f8b9](https://github.com/itohio/dndm/commit/575f8b9e0cc457e47e7764ccc9ee51bf3bc5b398)).

## Where it stands

At [2262b05](https://github.com/itohio/dndm/commit/2262b0536b64d444d48ddd36655aff320c0dc1b4), on 2026-12-18, the repository has 121 commits: 57 in 2024, 8 in 2025 and 56 in 2026. I have not run or built any of it for this post, so I say nothing about what works. The wire format, and how small devices speak it, are for a separate post.
