---
title: "DNDM: named data messaging for robots, in Go"
date: 2026-12-18T03:00:00+02:00
draft: false
slug: dndm-what-and-why
description: "Why a robot's programs should ask for data by name, not by address: the problem, what named data networking does, and how DNDM, my Go library, adapts it."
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

A robot has a temperature sensor, a screen and a logger. The logger wants every reading, and whoever writes it has to answer a question that has nothing to do with temperature: where is the sensor? Which machine, which port, which address? Then the sensor moves to another board, and every program that held its address is wrong. I wanted programs to ask for what they need by name, and to leave the finding to the library.

DNDM stands for Decentralized Named Data Messaging. It is a Go library, a framework for seamless decentralised, distributed and modular architectures, primarily for robotic applications. It is inspired by LibP2P, Named Data Networks, Pub/Sub architectures and ROS. The code is on GitHub: [itohio/dndm](https://github.com/itohio/dndm). This post is the idea: the problem, the answer that named data networking gives, and how DNDM takes it and changes it. The bytes on the wire, and how a small device speaks them, are in [the next post](/blog/dndm-wire-small-devices/), which also explains why I chose protobuf for the messages.

One limit first. I ran nothing of DNDM for this post: what I say about it is what the code says, as I read it at [the version I read](https://github.com/itohio/dndm/tree/455b147bc9fb8ba09ae3c35f72ade866463660bf/). Where a sentence is my reasoning and not a source, I say so.

## Where it came from

DNDM was inspired by work on distributed, decentralised, autonomous routing protocols, mainly the data mesh part that I found during research, and by named data networks. Distributed networks and autonomous routing interest me a great deal, so I tried to build a named-data-network variant of my own. I had been working on one for my autonomous robot anyway, even before the data mesh material, and DNDM is that attempt.

Before the Go library there was an earlier version of this in Python, in my personal repositories. It worked very well, but slowly. That code is not in the dndm repository and I link nothing for it. I wanted to fold DNDM into EasyRobot, but decided a separate library was best.

The README says the inspiration in its own words: LibP2P, Named Data Networks, general Pub/Sub architectures and ROS. Today's README puts it in one line, and adds that the main purpose is a framework for seamless decentralised, distributed and modular architectures, primarily for robotic applications.

## The problem: who talks to whom

The NDN project, which I come to below, starts from how the Internet was built. In its words, the Internet "was designed as a communication network so the only entities that could be named in its packets were communication endpoints", and it is now used mostly as a distribution network ([NDN executive summary](https://named-data.net/project/execsummary/)). That is the project arguing for its own design, so take it as an argument. But it names the thing that bothers me in a robot: the packet says where, and the program has to know where.

There are three common answers, and I will say plainly what each costs me. The costs below are my reading of how each works, not measurements; I found nothing that measures them.

- **Talk to an address.** The robot connects to the sensor. That is simple and fast, and the robot has to know the sensor, and so does the UI, and so does the logger. Move the sensor and you update every client.
- **Use a broker.** MQTT is "a Client Server publish/subscribe messaging transport protocol", with a Server that "acts as an intermediary between Clients which publish Application Messages and Clients which have made Subscriptions" ([MQTT 5.0](https://docs.oasis-open.org/mqtt/mqtt/v5.0/mqtt-v5.0.html)). Publishers and subscribers no longer know each other. But the broker is a place, and every client has to know it and reach it.
- **Call a method.** With gRPC "a client application can directly call a method on a server application on a different machine as if it were a local object", through a stub generated from a service definition ([gRPC](https://grpc.io/docs/what-is-grpc/introduction/)). The caller still addresses a callee.

Each of the three removes one question and keeps another. Hand-written packet formats, and keeping both sides of a link in step as they change, are a fourth cost; [the next post](/blog/dndm-wire-small-devices/) is about that one.

## Named data networking

Named data networking, NDN, is a research project that changes what a packet names. It keeps the Internet's thin waist but removes "the restriction that packets can only name communication endpoints", so that the name in a packet "can be anything — an endpoint, a chunk of movie or book, a command to turn on some lights" ([executive summary](https://named-data.net/project/execsummary/)). Names are chosen by applications and are opaque to the network, hierarchical like `/parc/videos/WidgetA.mpg` ([NDN technical report](https://named-data.net/wp-content/uploads/TR001ndn-proj.pdf), 2.2.1).

The way it works is driven by the receiver. A consumer sends an **Interest** packet that carries the name of the data it wants. When it reaches a node that has the data, a **Data** packet comes back, carrying the name, the content and the producer's signature, along the path the Interest took. "Neither Interest nor Data packets carry any host or interface addresses", the report says (2.2). A router remembers each Interest it forwards in a **Pending Interest Table**, so it knows where to send the Data back, and it can keep the Data in a **Content Store**, so that it can answer the next Interest for the same name itself (2.2, 2.2.4, 2.2.5).

<div><a href="named-data.svg"><img src="named-data.svg" width="1100" height="620" loading="lazy" title="Animation: asking by address, by NDN name and by DNDM route. Tap for full size." alt="Animation in three parts. By address, a robot and a UI need the sensor address and every client is told when it moves. In NDN an Interest for a name crosses routers, Data returns, and a router answers a second Interest from its copy. In DNDM an intent and an interest on a route are linked."></a></div>

*Illustration: three ways to get data from a sensor to a robot. Drawn by me from the descriptions above, not from the papers' figures and not a measurement. Tap for full size.*

Two properties matter to me. The consumer never names a host. And what comes back is meaningful wherever it came from, which is why a router can cache it, and it carries the producer's signature ([report](https://named-data.net/wp-content/uploads/TR001ndn-proj.pdf), 2.2.4).

## How DNDM takes it, and where it differs

DNDM keeps the idea that data is addressed by a name. A **route** is the message type and a path, `MessageName@path`, for example `SensorData@sensors.temperature` ([route.go](https://github.com/itohio/dndm/blob/455b147bc9fb8ba09ae3c35f72ade866463660bf/route.go#L71-L73), [README](https://github.com/itohio/dndm/blob/455b147bc9fb8ba09ae3c35f72ade866463660bf/README.md#L54)). A subscriber says what it wants, `Subscribe(path, msg)`, and a publisher says what it offers, `Publish(path, msg)`; neither names a host or a peer ([Publish](https://github.com/itohio/dndm/blob/455b147bc9fb8ba09ae3c35f72ade866463660bf/dndm.go#L101), [Subscribe](https://github.com/itohio/dndm/blob/455b147bc9fb8ba09ae3c35f72ade866463660bf/dndm.go#L142)).

The meeting works through two declarations. An **Intent** says "I can publish this route". An **Interest** says "I want this route". When an Interest matches an Intent they are linked, and the Intent is told that someone is interested, so it starts publishing instead of publishing into the void ([README](https://github.com/itohio/dndm/blob/455b147bc9fb8ba09ae3c35f72ade866463660bf/README.md#L47-L51)). The same API works inside one process, over a link such as TCP, UDP or serial, and over a mesh of peers, because the Router holds endpoints of those kinds ([README](https://github.com/itohio/dndm/blob/455b147bc9fb8ba09ae3c35f72ade866463660bf/README.md#L61-L65)).

I took the idea and not the whole design, and these are the differences, all from the code:

- **An Interest here is a standing subscription,** not a one-shot request. It delivers messages while a matching Intent exists ([interest.go](https://github.com/itohio/dndm/blob/455b147bc9fb8ba09ae3c35f72ade866463660bf/interest.go#L24-L28)). In NDN an Interest pulls one Data.
- **There is an Intent,** a producer-side declaration that NDN has no counterpart of.
- **The name is typed.** The route carries the protobuf message name, so a name also says what the data is.
- **Matching is on the exact route.** The linker looks a route up by its id ([linker.go](https://github.com/itohio/dndm/blob/455b147bc9fb8ba09ae3c35f72ade866463660bf/linker.go#L106-L111)), and a peer is chosen for forwarding by a simple prefix test on the path ([peer.go](https://github.com/itohio/dndm/blob/455b147bc9fb8ba09ae3c35f72ade866463660bf/peer.go#L76-L78)). There is no longest-prefix matching on hierarchical names as in NDN's forwarding table.
- **No content store.** DNDM does not cache delivered data, and it does not answer from an intermediate cache. "Any node can answer" is true here only in the sense that any node holding a matching Intent can be linked to an Interest.
- **A message has no name of its own.** DNDM names routes, not individual messages; the header has a timestamp, a type, a `want_result` flag, a `signature` field and the route ([header.proto](https://github.com/itohio/dndm/blob/455b147bc9fb8ba09ae3c35f72ade866463660bf/proto/types/core/header.proto#L24-L31)). The `signature` field is reserved and I do not claim any signing.
- **Hashed routes are an option.** A route can be written as `prefix#hash`, which hides the path and type; the hasher is handed in, with SHA-1 and FNV adapters you opt into. The code comment calls it an object-capability model, and the hash is an unkeyed SHA-1 of the type and path, so anyone who knows both can compute it. Read it as a way to avoid printing a name, not as security.

What I can say it solves, no more: a publisher and a subscriber meet by route name and type, with no address of either in my code; the Intent and Interest match links them and tells the publisher; one API covers in-process, link and mesh; and the type is checked through the protobuf name in the route. It does not do NDN's caching, multi-hop prefix routing or signed data.

## What is in the library

Described by what it is, from the code and the notes in the repository:

- a link protocol file with nanopb options, and a zero-allocation DATA codec, for small devices; a link that waits for a Hello before it carries data, route ids per session with a quarantine, and a cap on the table;
- a mesh that handles connection generations, refuses closed connections and breaks ties between simultaneous dials;
- a codec that reads whole frames with a cap on the body, and finds the next frame after a bad byte;
- logging that is opt-in, a no-op by default, with a test that library packages do not link `log/slog`;
- research notes in the repository on how named data networks deliver data and authenticate it, and how DNDM compares.

## Where it stands

I wrote this to say where DNDM comes from and what it borrows, not to claim that it works on a robot: the README's robot diagram is a design drawing, and I did not run DNDM for this post. What I did run, and measure, on the wire and on a small chip is in [the next post](/blog/dndm-wire-small-devices/).
