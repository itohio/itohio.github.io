---
title: "DNDM wire: one .proto, typed packets, small devices"
date: 2026-12-23T10:55:00+02:00
draft: false
slug: dndm-wire-small-devices
description: "Why I chose protobuf for DNDM, how one .proto gives host and TinyGo device the same typed packets, one frame byte by byte, and what it costs on an RP2040."
thumbnail: "thumbnail.png"
codeMaxLines: 25
author: admin
categories:
 - Technology
 - Robotics
tags:
 - Protobuf
 - DNDM
 - Go
 - TinyGo
 - RP2040
 - Robotics
 - Networking
 - Pub/Sub
---

Part 1 of 2 · Next: [Part 2 →](/blog/dndm-wire-small-devices-part-2/)

A Go program on my laptop and a TinyGo board at the other end of a serial cable have to agree, byte for byte, on what a packet means. A binary format does not complain when they disagree: it can decode a wrong number without an error. I wanted to write down once what a packet is, and let the tools do the rest. This post is about how DNDM does that with protobuf, and about the bytes that come out.

DNDM, Decentralized Named Data Messaging, is a Go library ([itohio/dndm](https://github.com/itohio/dndm)) that has to run on a small chip as well as on a laptop. It names data instead of addresses; [the first post](/blog/dndm-what-and-why/) says what that means and where the idea came from. This one is about the frame on the wire, how a TinyGo board talks DNDM with no Router, and how the arm's image shrank on an RP2040 as DNDM lost weight.

The dndm code I cite is [in this tree](https://github.com/itohio/dndm/commit/b8259bb5e44db5683152726b0a4d4a08b1909ece).

## Why protobuf

What I wanted from a packet format was small: easy to define, the same on every side, and checked by tools instead of by me. Protobuf's own overview describes it as a language-neutral mechanism for serializing structured data: you define the structure once in a `.proto` file and use generated code to write and read it in several languages ([protobuf overview](https://protobuf.dev/overview/)). The others, in a line each:

- **JSON** is text you can read and needs no schema ([RFC 8259](https://www.rfc-editor.org/rfc/rfc8259)); protobuf's own guide rates its JSON mapping below the binary format ([JSON guide](https://protobuf.dev/programming-guides/json/)).
- **CBOR** is binary and small, with no schema, so no generated types ([RFC 8949](https://www.rfc-editor.org/rfc/rfc8949)).
- **FlatBuffers** reads data in place with no parsing step, and its code is bigger ([FlatBuffers](https://flatbuffers.dev/)). Attractive for a microcontroller; I did not use it.
- **A hand-packed struct** is the smallest, but then field order, endianness and padding are the protocol, kept in step by hand.
- **gRPC** is not an alternative: it uses protobuf and adds service calls ([gRPC](https://grpc.io/docs/what-is-grpc/introduction/)). DNDM uses protobuf messages only, over its own framing.

What decides it for me is the numbered field. A field's number is what identifies it on the wire, and each field is sent as a tag, `(field_number << 3) | wire_type`, then a value. The numbers 1 to 15 take a one-byte tag, so the guide says to give them to the fields set most often ([encoding guide](https://protobuf.dev/programming-guides/encoding/)). The numbers are also the compatibility contract. Adding a field is safe: code built from the old file can still parse messages from the new one. You never reuse a number, and `reserved` stops anyone from doing it ([language guide](https://protobuf.dev/programming-guides/proto3/)). A fixed struct has no such room.

## One .proto, typed code on both sides

The smallest real file in the dndm repository is the example's `embedded.proto`: four messages in 27 lines. These are the first two ([the file](https://github.com/itohio/dndm/blob/b8259bb5e44db5683152726b0a4d4a08b1909ece/examples/embedded/proto/types/embedded.proto#L6-L14)):

```protobuf
// Counter message sent by embedded device
message Counter {
  int32 value = 1;
}

// Control message sent by host to embedded device
message Control {
  float n = 1;
}
```

A packet is a message. `Counter` goes from the device to the host, `Control` the other way. The other two, `Request` and `Response`, are a call and its answer.

<div><a href="one-proto.svg"><img src="one-proto.svg" width="1100" height="780" loading="lazy" title="Animation: one proto file, one command, the same typed message on both sides. Tap for full size." alt="Animation of a proto file with a Counter message turned by one command into a Counter type in a host and a device program. The host sets Value to 7, two bytes cross the wire, the device decodes 7. A new field is added; an older device still reads 7. A TypeScript payloads box shows the same proto file generating TypeScript too."></a></div>

One command, `make proto`, turns that file into Go with `buf` and a pinned `protoc-gen-go`, and the generated `.pb.go` files are committed. EasyRobot does the same, with 28 generated files under `types/` ([its `buf.gen.yaml`](https://github.com/itohio/EasyRobot/blob/dd28f15a/proto/buf.gen.yaml) lists the Go plugin only).

The same `.proto` files go to TypeScript too. dndm's [`examples/typescript`](https://github.com/itohio/dndm/tree/b8259bb5e44db5683152726b0a4d4a08b1909ece/examples/typescript) generates TypeScript from `link.proto` and `addrbook.proto` with [protobuf-es](https://github.com/bufbuild/protobuf-es), and Go and TypeScript read each other's payloads from golden files that are checked in. Each side compares the decoded fields, including a 64-bit integer above 2^53 that TypeScript reads as a `bigint`. The example covers payloads, not frames: the header, the length prefixes and the links are Go only, and dndm has no TypeScript client. The generation command is the example's own:

```sh
cd examples/typescript && npm ci --ignore-scripts && npm run gen
```

On every push and pull request to main, [CI](https://github.com/itohio/dndm/blob/b8259bb5e44db5683152726b0a4d4a08b1909ece/.github/workflows/go.yml) lints the protos, regenerates the Go and TypeScript code from clean, and fails on any difference from what is committed.

Both halves of the example then use the same generated type. The device makes a producer of `*types.Counter` ([device code](https://github.com/itohio/dndm/blob/b8259bb5e44db5683152726b0a4d4a08b1909ece/examples/embedded/embedded/main.go#L52-L58)), and the [host](https://github.com/itohio/dndm/blob/b8259bb5e44db5683152726b0a4d4a08b1909ece/examples/embedded/host/main.go#L58-L64) makes a consumer of the same type on the same route name:

```go
	// Create Counter producer
	counterProducer, err := bus.NewProducer[*types.Counter](ctx, router, "example.rp2040.counter")
	if err != nil {
		slog.Error("Failed to create counter producer", "err", err)
		os.Exit(1)
	}
	defer counterProducer.Close()
```

The type parameter is the contract. If I ask for a `*types.Control` on that route, or send a `Counter` where a `Control` is expected, the compiler stops me instead of the wire. The edge package does the same with [`Publish[T proto.Message]` and `Subscribe[T proto.Message]`](https://github.com/itohio/dndm/blob/b8259bb5e44db5683152726b0a4d4a08b1909ece/edge/edge.go#L125), and the route a message travels on is its message name plus a path (`proto.MessageName(msg) + "@" + path`, in [the route code](https://github.com/itohio/dndm/blob/b8259bb5e44db5683152726b0a4d4a08b1909ece/route.go#L71-L73)). The arm firmware in EasyRobot and the host use the same `manipulator.proto` messages, so a frame the arm sends is the host's `ManipulatorState` with no hand-written decoder between them.

The schema carries its own rules too. DNDM's link layer file sets them in a comment for every generator (`uint32` for ids and counters, enums that start at `*_UNSPECIFIED = 0`, field numbers 1 to 15 only for per-frame fields) and reserves `7 to 15` for future data-path fields ([the file](https://github.com/itohio/dndm/blob/b8259bb5e44db5683152726b0a4d4a08b1909ece/proto/types/link/link.proto#L5-L12)). The TinyGo arm uses protobuf-go-lite types.

The arm's own file shows the numbers at work. These are the fields `ManipulatorTarget` has after its first three ([in the arm's proto file](https://github.com/itohio/EasyRobot/blob/dd28f15a/proto/types/control/manipulator.proto#L80-L85)):

```protobuf
  // How the joints get there. Absent is TRACK (today's behaviour).
  ManipulatorMode mode = 4;
  // TIMED only: how long the move takes, in milliseconds. Must be above zero.
  uint32 duration_ms = 5;
  // TIMED only: the shape of the move. Absent is MINIMUM_JERK.
  EaseCurve curve = 6;
```

Each comment says what absence means. A sender that does not set `mode` is read as `TRACK`, which is the old behaviour, so a sender built from the older file and a receiver built from the newer one still agree.

## One frame, byte by byte

A frame is a big-endian preamble followed by a body. The preamble is a 4-byte magic number and a 4-byte body length. The body is a 4-byte header length, the encoded `types.Header`, a 4-byte message length and the encoded message ([the top of the codec](https://github.com/itohio/dndm/blob/b8259bb5e44db5683152726b0a4d4a08b1909ece/codec/codec.go#L1-L10)). A reader refuses a body shorter than 8 bytes or longer than 4 MiB, and a header longer than 2,048 bytes.

The header is a protobuf message ([the header definition](https://github.com/itohio/dndm/blob/b8259bb5e44db5683152726b0a4d4a08b1909ece/proto/types/core/header.proto#L24-L31)): `receive_timestamp` = 1, which the receiver overwrites on arrival, `timestamp` = 2, `type` = 3 (`MESSAGE` = 1), `want_result` = 4, `signature` = 5 and `route` = 6, a string. The example payload is the arm's `ManipulatorState` ([its definition](https://github.com/itohio/EasyRobot/blob/a44a3ac6/proto/types/control/manipulator.proto#L87-L91)): `joint_angles` = 1 and `joint_velocities` = 2, both repeated floats, and `timestamp` = 3, an int64.

<div><a href="frame.svg"><img src="frame.svg" width="1100" height="450" loading="lazy" title="Diagram: the 119-byte example frame, byte by byte. Tap for full size." alt="Diagram of a 119-byte DNDM frame. A 4-byte magic number, a body length of 111 and a header length of 69 come first. The 69-byte header holds a timestamp, a type, and a 59-byte route text. A message length of 34 and the 34-byte message follow."></a></div>

| Bytes | Field | Value |
|---|---|---|
| 0..3 | magic | `fa da be da` |
| 4..7 | body length | `0x6f` = 111 |
| 8..11 | header length | `0x45` = 69 |
| 12..17 | timestamp | `10 d2 85 d8 cc 04` |
| 18..19 | type | `18 01` = MESSAGE |
| 20..21 | route tag, length | `32 3b`, 59 |
| 22..80 | route text | 59 B of text |
| 81..84 | message length | `0x22` = 34 |
| 85..118 | `ManipulatorState` | 34 B |

The body length, 111, is 4 + 69 + 4 + 34. A golden test in EasyRobot pins this frame, one hex row per field, and "Try it" below runs it.

The example fixes the header timestamp. The arm stamps each frame it sends with the time in nanoseconds, which is a 9-byte varint where the example's 1234567890 takes 5. So a real frame is 123 bytes, with header length 73 and body length 115, and it differs on every send. Every other byte is the same: the arm sends this frame with a different timestamp.

The route is `MessageName@path`: `types.control.ManipulatorState@easyrobot.manipulator.planar`. That is an example route; the arm firmware uses `easyrobot.manipulator.raw`. The route text is 59 of the 119 bytes, and a hashed route, `prefix#hash`, is the shorter id. The hasher is handed in by the caller.

The frame has no checksum. Neither `codec` nor `network/stream` has a CRC or a checksum. A reader finds a frame by the magic number and the length checks. When the magic is wrong or the length is out of range, [`FrameReader.Next`](https://github.com/itohio/dndm/blob/b8259bb5e44db5683152726b0a4d4a08b1909ece/codec/frame_reader.go#L79) drops to `resync`, which searches for the next magic. That is the first bug in the list at the end.

The next part puts this frame on a small device and measures what it costs.

Part 1 of 2 · Next: [Part 2 →](/blog/dndm-wire-small-devices-part-2/)
