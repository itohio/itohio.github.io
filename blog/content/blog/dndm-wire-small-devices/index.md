---
title: "DNDM wire: one .proto, typed packets, small devices"
date: 2026-12-18T04:30:00+02:00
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

A Go program on my laptop and a TinyGo board at the other end of a serial cable have to agree, byte for byte, on what a packet means. A binary format does not complain when they disagree: it can decode a wrong number without an error. I wanted to write down once what a packet is, and let the tools do the rest. This post is about how DNDM does that with protobuf, and about the bytes that come out.

DNDM, Decentralized Named Data Messaging, is a Go library ([itohio/dndm](https://github.com/itohio/dndm)) that has to run on a small chip as well as on a laptop. It names data instead of addresses; [the first post](/blog/dndm-what-and-why/) says what that means and where the idea came from. This one is about the frame on the wire, how a TinyGo board talks DNDM with no Router, and how the arm's image shrank on an RP2040 as DNDM lost weight.

The limits first, because they matter. Everything here is a host test, a host build or a TinyGo build size. Nothing in this post ran on a chip. The dndm code I cite is [in this tree](https://github.com/itohio/dndm/commit/455b147bc9fb8ba09ae3c35f72ade866463660bf).

## Why protobuf

What I wanted from a packet format was small: easy to define, the same on every side, and checked by tools instead of by me. Protobuf's own overview describes it as a language-neutral mechanism for serializing structured data: you define the structure once in a `.proto` file and use generated code to write and read it in several languages ([protobuf overview](https://protobuf.dev/overview/)). The others, in a line each:

- **JSON** is text you can read and needs no schema ([RFC 8259](https://www.rfc-editor.org/rfc/rfc8259)); protobuf's own guide rates its JSON mapping below the binary format ([JSON guide](https://protobuf.dev/programming-guides/json/)).
- **CBOR** is binary and small, with no schema, so no generated types ([RFC 8949](https://www.rfc-editor.org/rfc/rfc8949)).
- **FlatBuffers** reads data in place with no parsing step, and its code is bigger ([FlatBuffers](https://flatbuffers.dev/)). Attractive for a microcontroller; I did not use it.
- **A hand-packed struct** is the smallest, but then field order, endianness and padding are the protocol, kept in step by hand.
- **gRPC** is not an alternative: it uses protobuf and adds service calls ([gRPC](https://grpc.io/docs/what-is-grpc/introduction/)). DNDM uses protobuf messages only, over its own framing.

What decides it for me is the numbered field. A field's number is what identifies it on the wire, and each field is sent as a tag, `(field_number << 3) | wire_type`, then a value. The numbers 1 to 15 take a one-byte tag, so the guide says to give them to the fields set most often ([encoding guide](https://protobuf.dev/programming-guides/encoding/)). The numbers are also the compatibility contract. Adding a field is safe: code built from the old file can still parse messages from the new one. You never reuse a number, and `reserved` stops anyone from doing it ([language guide](https://protobuf.dev/programming-guides/proto3/)). A fixed struct has no such room.

## One .proto, typed code on both sides

The smallest real file in the dndm repository is the example's `embedded.proto`: four messages in 27 lines. These are the first two ([the file](https://github.com/itohio/dndm/blob/455b147bc9fb8ba09ae3c35f72ade866463660bf/examples/embedded/proto/types/embedded.proto#L6-L14)):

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

<div><a href="one-proto.svg"><img src="one-proto.svg" width="1100" height="780" loading="lazy" title="Animation: one proto file becomes a typed message on both sides. Tap for full size." alt="Animation of a proto file with a Counter message turned by one command into a Counter type in a host and a device program. The host sets Value to 7, two bytes cross the wire, the device decodes 7. A new field is added; an older device still reads 7. A dashed TypeScript box says not in my repo."></a></div>

*Illustration: one proto file, one command, the same typed message on both sides, and what happens when a field is added. The two wire bytes are the encoding rule above worked out, not a capture. Tap for full size.*

One command, `make proto`, turns that file into Go with `buf` and a pinned `protoc-gen-go`, and the generated `.pb.go` files are committed. EasyRobot does the same, with 28 generated files under `types/` ([its `buf.gen.yaml`](https://github.com/itohio/EasyRobot/blob/dd28f15a/proto/buf.gen.yaml) lists the Go plugin only).

Both halves of the example then use the same generated type. The device makes a producer of `*types.Counter` ([device code](https://github.com/itohio/dndm/blob/455b147bc9fb8ba09ae3c35f72ade866463660bf/examples/embedded/embedded/main.go#L52-L58)), and the [host](https://github.com/itohio/dndm/blob/455b147bc9fb8ba09ae3c35f72ade866463660bf/examples/embedded/host/main.go#L58-L64) makes a consumer of the same type on the same route name:

```go
	// Create Counter producer
	counterProducer, err := bus.NewProducer[*types.Counter](ctx, router, "example.rp2040.counter")
	if err != nil {
		slog.Error("Failed to create counter producer", "err", err)
		os.Exit(1)
	}
	defer counterProducer.Close()
```

The type parameter is the contract. If I ask for a `*types.Control` on that route, or send a `Counter` where a `Control` is expected, the compiler stops me instead of the wire. The edge package does the same with [`Publish[T proto.Message]` and `Subscribe[T proto.Message]`](https://github.com/itohio/dndm/blob/455b147bc9fb8ba09ae3c35f72ade866463660bf/edge/edge.go#L125), and the route a message travels on is its message name plus a path (`proto.MessageName(msg) + "@" + path`, in [the route code](https://github.com/itohio/dndm/blob/455b147bc9fb8ba09ae3c35f72ade866463660bf/route.go#L71-L73)). The arm firmware in EasyRobot and the host use the same `manipulator.proto` messages, so a frame the arm sends is the host's `ManipulatorState` with no hand-written decoder between them.

The schema carries its own rules too. DNDM's link layer file sets them in a comment for every generator (`uint32` for ids and counters, enums that start at `*_UNSPECIFIED = 0`, field numbers 1 to 15 only for per-frame fields) and reserves `7 to 15` for future data-path fields ([the file](https://github.com/itohio/dndm/blob/455b147bc9fb8ba09ae3c35f72ade866463660bf/proto/types/link/link.proto#L5-L12)). The TinyGo arm uses protobuf-go-lite types.

The arm's own file shows the numbers at work. These are the fields `ManipulatorTarget` has after its first three ([in the arm's proto file](https://github.com/itohio/EasyRobot/blob/dd28f15a/proto/types/control/manipulator.proto#L80-L85)):

```protobuf
  // How the joints get there. Absent is TRACK (today's behaviour).
  ManipulatorMode mode = 4;
  // TIMED only: how long the move takes, in milliseconds. Must be above zero.
  uint32 duration_ms = 5;
  // TIMED only: the shape of the move. Absent is MINIMUM_JERK.
  EaseCurve curve = 6;
```

Each comment says what absence means. A sender that does not set `mode` is read as `TRACK`, which is the old behaviour, so a sender built from the older file and a receiver built from the newer one still agree. No old firmware has parsed a new message on a board.

## One frame, byte by byte

A frame is a big-endian preamble followed by a body. The preamble is a 4-byte magic number and a 4-byte body length. The body is a 4-byte header length, the encoded `types.Header`, a 4-byte message length and the encoded message ([the top of the codec](https://github.com/itohio/dndm/blob/455b147bc9fb8ba09ae3c35f72ade866463660bf/codec/codec.go#L1-L10)). A reader refuses a body shorter than 8 bytes or longer than 4 MiB, and a header longer than 2,048 bytes.

The header is a protobuf message ([the header definition](https://github.com/itohio/dndm/blob/455b147bc9fb8ba09ae3c35f72ade866463660bf/proto/types/core/header.proto#L24-L31)): `receive_timestamp` = 1, which the receiver overwrites on arrival, `timestamp` = 2, `type` = 3 (`MESSAGE` = 1), `want_result` = 4, `signature` = 5 and `route` = 6, a string. The example payload is the arm's `ManipulatorState` ([its definition](https://github.com/itohio/EasyRobot/blob/a44a3ac6/proto/types/control/manipulator.proto#L87-L91)): `joint_angles` = 1 and `joint_velocities` = 2, both repeated floats, and `timestamp` = 3, an int64.

<div><a href="frame.svg"><img src="frame.svg" width="1100" height="450" loading="lazy" title="Diagram: one DNDM frame, byte by byte. Tap for full size." alt="Diagram of a 119-byte DNDM frame drawn from the test that pins it. A 4-byte magic number, a body length of 111 and a header length of 69 come first. The 69-byte header holds a timestamp, a type, and a 59-byte route text. A message length of 34 and the 34-byte message follow."></a></div>

*Diagram: the 119-byte example frame, with its header timestamp fixed at 1234567890. Drawn from the bytes of the golden test, not a capture; a frame the arm sends is 123 bytes. The first bar is to scale and the two zoomed rows are not. Tap for full size.*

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

The frame has no checksum. Neither `codec` nor `network/stream` has a CRC or a checksum. A reader finds a frame by the magic number and the length checks. When the magic is wrong or the length is out of range, [`FrameReader.Next`](https://github.com/itohio/dndm/blob/455b147bc9fb8ba09ae3c35f72ade866463660bf/codec/frame_reader.go#L79) drops to `resync`, which searches for the next magic. That is the first bug in the list at the end.

## A small device on the wire: edge

The `edge` package connects a small device, such as a microcontroller on a serial line, to a DNDM host with no Router, no Container and no typed-bus converters on the device. A `Node` is a remote endpoint over a plain stream on one link. The host side does not change: a Router with a remote endpoint on the other end of the line sees the device as any other remote peer. `Publish` and `Subscribe` register typed routes. `Out.Send` never waits, and `In` delivers what the host sends.

<div><a href="edge.svg"><img src="edge.svg" width="1100" height="330" loading="lazy" title="Diagram: a device on the DNDM wire through edge. Tap for full size." alt="Diagram of a host and a small device joined by a plain stream. The host has a Router and a remote endpoint. The device has an edge Node over the stream with no Router, holding one Out for the state and two Ins for the target and the config. State goes to the host; target and config come back."></a></div>

*Diagram: the host, the line and the device. Drawn from the package documentation, not a capture. Tap for full size.*

This is the example from the package documentation ([the file](https://github.com/itohio/dndm/blob/455b147bc9fb8ba09ae3c35f72ade866463660bf/edge/doc.go#L15-L34); the leading `//` and tab are removed):

```go
link := devices.NewBlockingSerial(machine.Serial) // any io.ReadWriter
n := edge.New(link, "easyrobot.manipulator")
state, _ := edge.Publish[*types.ManipulatorState](n, "easyrobot.manipulator.raw")
target, _ := edge.Subscribe[*types.ManipulatorTarget](n, "easyrobot.manipulator.raw.target")
config, _ := edge.Subscribe[*types.ManipulatorConfig](n, "easyrobot.manipulator.raw.config")
go n.Run(ctx) // returns when ctx ends or the link closes

tick := time.NewTicker(100 * time.Millisecond)
for {
	select {
	case m := <-config.C():
		handleConfig(m.(*types.ManipulatorConfig))
	case m := <-target.C():
		handleTarget(m.(*types.ManipulatorTarget))
	case <-tick.C:
		if s := updateMotion(); s != nil {
			_ = state.Send(s) // ErrNoInterest before the host subscribes: drop it, carry on
		}
	}
}
```

`handleConfig`, `handleTarget` and `updateMotion` are placeholders. The arm firmware, `drivers/manipulator` in [EasyRobot](https://github.com/itohio/EasyRobot), is a real program on `dndm/edge`: [`Open`](https://github.com/itohio/EasyRobot/blob/f60770979f680fec20df58aa8dd35ee1bb743701/drivers/manipulator/link/open.go#L24-L39) calls `edge.New`, `edge.Publish` for `ManipulatorState` on the path, and `edge.Subscribe` for the path plus `.config` and the path plus `.target`. [`main.go`](https://github.com/itohio/EasyRobot/blob/f60770979f680fec20df58aa8dd35ee1bb743701/drivers/manipulator/main.go#L123) calls it over `devices.NewBlockingSerial(uart)` and sends the state, ignoring `edge.ErrNoInterest`. There is no Router and no `x/bus` in it.

The package is small: `New`, `Run` and `Close`; `Publish[T]` gives an `*Out[T]` with `Send`, and `Subscribe[T]` an `*In[T]` with `C()` and `Recv(ctx)`; and four errors, `ErrNoInterest` (a `Send` before the host has subscribed), `ErrTooFast`, `ErrClosed` and `ErrRunning`. On the host, `Out.Send` allocates nothing and receiving costs 4 allocations, the same as the plain stream's own read. The edge starts 4 goroutines: the link reader, the TTL renewal timer, a forwarder for the host's interest and a watchdog for the host's intent. It is not goroutine-free, and I have no goroutine count for a TinyGo target.

## How big it is

The sizes are what TinyGo 0.43.0 (Go 1.27.2) prints with `-size`: flash, and static RAM (data and bss), with no heap or stacks. As DNDM lost weight, the arm's image on an RP2040 fell from 894.6 KB to 486.5 KB of flash, and from 115.3 KB to 35.9 KB of RAM.

<div><a href="sizes.svg"><img src="sizes.svg" width="1100" height="400" loading="lazy" title="Diagram: the arm image on an RP2040 after each dndm change. Tap for full size." alt="Bar chart drawn from TinyGo size output. Flash falls from 894.6 KB to 790.3, 536.7 and 486.5 KB over four dndm versions, and static RAM falls from 115.3 KB to 58.8, 35.9 and 35.9 KB. One program, one target; only dndm changes."></a></div>

*Diagram: flash and static RAM of one program at four dndm versions. Drawn from the size output, not a capture. Tap for full size.*

| Build | Flash B | RAM B |
|---|---|---|
| the arm as pushed, `xiao-rp2040` | 459,772 | 33,756 |
| stand-in, before the changes | 894,596 | 115,296 |
| mocks out of the root package | 790,292 | 58,808 |
| logging opt-in | 536,660 | 35,948 |
| route hash opt-in | 486,452 | 35,892 |

The first row is the arm firmware as pushed in EasyRobot, and you can rebuild it:

```sh
git clone \
  https://github.com/itohio/EasyRobot
cd EasyRobot
git checkout \
  f60770979f680fec20df58aa8dd35ee1bb743701
GOWORK=off tinygo build \
  -target=xiao-rp2040 \
  -size short -o arm.uf2 \
  ./drivers/manipulator
```

The other four rows are one program, EasyRobot's `drivers/manipulator` built for `waveshare-rp2040-zero`, a stand-in for the XIAO RP2040, through a scratch `go.work`. Only dndm changes between those rows, so do not compare them with the first row, which is another EasyRobot tree and another dndm.

Why was the start so big? Mostly what dndm pulled in: `log/slog` with its JSON writer, about 260 KB of flash and 23 KB of RAM; `testify/mock`, through mock files in the root package, about 180 KB and 78 KB; and `crypto/sha1` with the crypto it drags in, about 63 KB. These are rounded estimates, and the rows above are the measured effects. dndm did not even compile for a 32-bit chip at first: `MagicNumber` overflowed `int` in the codec, which is fixed.

Three per-message changes cut host allocations: `handleMsg` from 7 per received message to none when the channel has room, `EncodeMessage` from 1 per frame to none, and a one-intent `FanOutIntent.Send` from 4 and a new goroutine to neither. Each makes the arm image a little bigger. The edge, probed with no Router (one link, a state route out, a config and a target route in), is about 427 KB of flash and 32.8 KB of RAM on an RP2040, and the edge package costs 196 B of flash and 4 B of RAM more than the same thing assembled by hand. The probe programs and the stand-in builds are scratch builds with no command here; the pushed arm is the build you can rerun.

## The SAMD21 attempt

I also tried the XIAO SAMD21, which has 248 KiB of flash and 32 KiB of RAM. Flash can be made to fit: the edge assembly with protobuf-go-lite types is 165,408 B of flash and 8,964 B of RAM, and it links. RAM is what did not fit. In a 64-bit host process, the live heap after GC was 36,512 B for the edge assembly with the host not pinging, and 56,480 to 61,152 B on the router path, against a heap region of about 23 KB on the real image. Goroutines cost heap too, because TinyGo gives each a 2,048 B stack from the same heap. So DNDM and the edge are not supported on the SAMD21, and I chose the RP2040 for the arm.

## Bugs the work found

Each of these has a test that fails before the fix and passes after it.

- **One bad byte ended the stream.** The codec could not resync. The fix is `FrameReader`, described above.
- **Idle routes died.** Each registration asked for a 1-minute TTL and nothing renewed it. On the host, a config sent after 1 m 15 s idle got "no interest" and the edge received none; with the TTL off the send succeeded. The fix renews each registration at half its TTL, so a registration is sent twice per TTL, one renewal can be lost, and a peer that is gone stops renewing and still expires after one TTL.
- **A second `Init` started a second reader** on the same stream: a test harness showed `bad frame: magic` errors and a race report. It now returns `ErrAlreadyInitialized`.
- **A `Container` hung on a closed link,** because the close callback waited for its own reader. The callback now forgets the endpoint instead of closing it again.
- **A closed `Stream` still wrote,** and `Close` hung on a stuck link. It now returns `ErrClosed` without touching the link.

One bug is open: a bare hashed route id fails `RouteFromString` on the remote endpoint, and [a test](https://github.com/itohio/dndm/blob/455b147bc9fb8ba09ae3c35f72ade866463660bf/route_hash_test.go#L44) pins it.

## Try it

To run the golden frame tests from a clone of EasyRobot, both of which pass:

```sh
git clone \
  https://github.com/itohio/EasyRobot
cd EasyRobot
git checkout \
  176a2dace31a09641c6a79b3c0051448f8c7e73e
go test -count=1 -v \
  -run GoldenFrame \
  ./drivers/manipulator/link
```

To generate the example's types and build both halves, from a clone of dndm (`make proto` rewrites `types/embedded.pb.go`; the committed binaries in `bin/` are overwritten by `make build`):

```sh
git clone \
  https://github.com/itohio/dndm
cd dndm
git checkout \
  455b147bc9fb8ba09ae3c35f72ade866463660bf
cd examples/embedded
make proto
git status --short types
make build
```

`make proto` gives a `types/embedded.pb.go` byte-identical to the committed one, and `make build` builds both programs. I have not run the two programs together.

## What is missing

There is no TypeScript client generated from the same `.proto` files, no CI step that lints the schema and checks the generated files are fresh, no `Poll()` for boards with 32 KiB of RAM, and the hashed-route bug is open. The code is in [itohio/dndm](https://github.com/itohio/dndm) and the arm is in [EasyRobot](https://github.com/itohio/EasyRobot).
