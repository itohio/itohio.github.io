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

DNDM stands for Decentralized Named Data Messaging. It is a Go library for decentralised, distributed and modular robot software, inspired by LibP2P, Named Data Networks, Pub/Sub architectures and ROS. The code is on GitHub: [itohio/dndm](https://github.com/itohio/dndm). This post is the idea: the problem, the answer that named data networking gives, and how DNDM takes it and changes it.

The code this post describes is [here](https://github.com/itohio/dndm/tree/455b147bc9fb8ba09ae3c35f72ade866463660bf/).

## Where it came from

DNDM comes from work on distributed, decentralised, autonomous routing protocols, mainly the data mesh part that I found during research, and from named data networks. Distributed networks and autonomous routing interest me a great deal, so I tried to build a named-data-network variant of my own. I had been working on one for my autonomous robot anyway, and DNDM is that attempt.

Before the Go library there was an earlier version in Python, in my personal repositories: [EasyVision](https://github.com/foxis/EasyVision), which used Pyro for RPC. It worked really nicely over a 1 Gbps link inside a cluster, but I could not get decent frame rates for stereo images, because every frame was copied between processes. I tried shared buffers and clever tricks, and it was still slow and inefficient. Later I started learning Go, and found it much more fun to think asynchronously and to share by communicating rather than communicate by sharing. I also wanted type safety. My first version in Go was a kind of clone of the Python design, with huge messages. I had an idea of how graphs of channels would look, but I could not connect the dots. Then I learned about [NATS](https://nats.io) and about named data networking, [NDN](https://named-data.net), and it all clicked. I started designing and implementing an extremely simple intent- and interest-based system, which I called DNDM, to be used on all abstraction levels and all communication layers: on the edge, on SBCs and over the internet. Over the internet I still use battle-tested NATS for message passing, or WebRTC. I wanted to fold DNDM into EasyRobot, but decided a separate library was best.

## The problem: who talks to whom

The NDN project, which I come to below, argues that the Internet "was designed as a communication network so the only entities that could be named in its packets were communication endpoints" ([NDN executive summary](https://named-data.net/project/execsummary/)). That is the project arguing for its own design, but it names the thing that bothers me in a robot: the packet says where, and the program has to know where.

There are three common answers, and each costs something.

- **Talk to an address.** The robot connects to the sensor. That is simple and fast, and the robot has to know the sensor, and so does the UI, and so does the logger. Move the sensor and you update every client.
- **Use a broker.** With MQTT a broker sits between publishers and subscribers ([MQTT 5.0](https://docs.oasis-open.org/mqtt/mqtt/v5.0/mqtt-v5.0.html)), so they no longer know each other. But the broker is a place, and every client has to know it and reach it.
- **Call a method.** With gRPC a client calls a method on a server through a generated stub ([gRPC](https://grpc.io/docs/what-is-grpc/introduction/)). The caller still addresses a callee.

Each of the three removes one question and keeps another. Hand-written packet formats, and keeping both sides of a link in step as they change, are a fourth cost; [the next post](/blog/dndm-wire-small-devices/) is about that one.

## Named data networking

NDN is a research project that changes what a packet names. It keeps the Internet's thin waist but removes "the restriction that packets can only name communication endpoints", so that the name in a packet "can be anything — an endpoint, a chunk of movie or book, a command to turn on some lights" ([executive summary](https://named-data.net/project/execsummary/)). Names are chosen by applications, hierarchical like `/parc/videos/WidgetA.mpg` ([NDN technical report](https://named-data.net/wp-content/uploads/TR001ndn-proj.pdf)).

It is driven by the receiver. A consumer sends an **Interest** packet that carries the name of the data it wants. When it reaches a node that has the data, a **Data** packet comes back along the path the Interest took, carrying the name, the content and the producer's signature. Neither packet carries any host or interface address. A router can keep the Data in a **Content Store**, so that it can answer the next Interest for the same name itself.

<div><a href="named-data.svg"><img src="named-data.svg" width="1100" height="620" loading="lazy" title="Animation: three ways to get data from a sensor to a robot. Tap for full size." alt="Animation in three parts. By address, a robot and a UI need the sensor address and every client is told when it moves. In NDN an Interest for a name crosses routers, Data returns, and a router answers a second Interest from its copy. In DNDM an intent and an interest on a route are linked."></a></div>

Two properties matter to me. The consumer never names a host. And what comes back is meaningful wherever it came from, which is why a router can cache it, and it carries the producer's signature.

## How DNDM takes it, and where it differs

DNDM keeps the idea that data is addressed by a name. A **route** is the message type and a path, `MessageName@path`, for example `SensorData@sensors.temperature` ([route.go](https://github.com/itohio/dndm/blob/455b147bc9fb8ba09ae3c35f72ade866463660bf/route.go#L71-L73)). A subscriber says what it wants, `Subscribe(path, msg)`, and a publisher says what it offers, `Publish(path, msg)`; neither names a host or a peer.

The meeting works through two declarations. An **Intent** says "I can publish this route". An **Interest** says "I want this route". When an Interest matches an Intent they are linked, and the Intent is told that someone is interested, so it starts publishing instead of publishing into the void ([README](https://github.com/itohio/dndm/blob/455b147bc9fb8ba09ae3c35f72ade866463660bf/README.md#L47-L51)). The same API works inside one process, over a link such as TCP, UDP or serial, and over a mesh of peers, because the Router holds endpoints of those kinds ([README](https://github.com/itohio/dndm/blob/455b147bc9fb8ba09ae3c35f72ade866463660bf/README.md#L61-L65)).

I took the idea and not the whole design, and these are the differences:

- **An Interest here is a standing subscription,** not a one-shot request. It delivers messages while a matching Intent exists ([interest.go](https://github.com/itohio/dndm/blob/455b147bc9fb8ba09ae3c35f72ade866463660bf/interest.go#L24-L28)). In NDN an Interest pulls one Data.
- **There is an Intent,** a producer-side declaration that NDN has no counterpart of.
- **The name is typed.** The route carries the protobuf message name, so a name also says what the data is.
- **Matching is on the exact route,** with a simple prefix test on the path to choose a peer for forwarding. There is no longest-prefix matching on hierarchical names as in NDN.
- **No content store.** DNDM does not cache delivered data. "Any node can answer" is true here only in the sense that any node holding a matching Intent can be linked to an Interest.
- **A message has no name of its own.** DNDM names routes, not individual messages. The header has a `signature` field, and it is reserved: I do not claim any signing.
- **Hashed routes are an option.** A route can be written as `prefix#hash` to avoid printing a name. The hash is an unkeyed SHA-1 of the type and path, so anyone who knows both can compute it: it is not security.

What it solves: a publisher and a subscriber meet by route name and type, with no address of either in my code; the Intent and Interest match links them and tells the publisher; one API covers in-process, link and mesh; and the type is checked through the protobuf name in the route. It does not do NDN's caching, multi-hop prefix routing or signed data.

## Where it stands

DNDM is a Go library. Besides the routes above it has a link protocol and codec for small devices, and a mesh of peers. The robot diagram in the README is a design drawing. The wire, and how small devices speak it, are in [the next post](/blog/dndm-wire-small-devices/).
