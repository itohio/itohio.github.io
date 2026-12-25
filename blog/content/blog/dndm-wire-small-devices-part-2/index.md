---
title: "DNDM wire: one .proto, typed packets, small devices, part 2: A small device on the wire: edge"
date: 2026-12-25T18:10:00+02:00
draft: false
slug: dndm-wire-small-devices-part-2
description: "How the dndm edge program puts protobuf frames on an RP2040 or SAMD21, what it costs in flash and RAM, the bugs the work found, and what is still missing."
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

*[← Part 1](/blog/dndm-wire-small-devices/) · Part 2 of 2*

This is part 2 of the DNDM wire post. [Part 1](/blog/dndm-wire-small-devices/) covers why protobuf, the one `.proto`, and one frame byte by byte.

## A small device on the wire: edge

The `edge` package connects a small device, such as a microcontroller on a serial line, to a DNDM host with no Router, no Container and no typed-bus converters on the device. A `Node` is a remote endpoint over a plain stream on one link. The host side does not change: a Router with a remote endpoint on the other end of the line sees the device as any other remote peer. `Publish` and `Subscribe` register typed routes. `Out.Send` never waits, and `In` delivers what the host sends.

<div><a href="edge.svg"><img src="edge.svg" width="1100" height="330" loading="lazy" title="Diagram: the host, the line and the device. Tap for full size." alt="Diagram of a host and a small device joined by a plain stream. The host has a Router and a remote endpoint. The device has an edge Node over the stream with no Router, holding one Out for the state and two Ins for the target and the config. State goes to the host; target and config come back."></a></div>

This is the example from the package documentation ([the file](https://github.com/itohio/dndm/blob/b8259bb5e44db5683152726b0a4d4a08b1909ece/edge/doc.go#L15-L34); the leading `//` and tab are removed):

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

The package is small: `New`, `Run` and `Close`; `Publish[T]` gives an `*Out[T]` with `Send`, and `Subscribe[T]` an `*In[T]` with `C()` and `Recv(ctx)`; and four errors, `ErrNoInterest` (a `Send` before the host has subscribed), `ErrTooFast`, `ErrClosed` and `ErrRunning`. On the host, `Out.Send` allocates nothing and receiving costs 4 allocations, the same as the plain stream's own read. The edge starts 4 goroutines: the link reader, the TTL renewal timer, a forwarder for the host's interest and a watchdog for the host's intent. It is not goroutine-free.

## How big it is

The sizes are what TinyGo 0.43.0 (Go 1.27.2) prints with `-size`: flash, and static RAM (data and bss), with no heap or stacks. As DNDM lost weight, the arm's image on an RP2040 fell from 894.6 KB to 486.5 KB of flash, and from 115.3 KB to 35.9 KB of RAM.

<div><a href="sizes.svg"><img src="sizes.svg" width="1100" height="400" loading="lazy" title="Diagram: flash and static RAM of one program at four dndm versions. Tap for full size." alt="Bar chart of TinyGo size output. Flash falls from 894.6 KB to 790.3, 536.7 and 486.5 KB over four dndm versions, and static RAM falls from 115.3 KB to 58.8, 35.9 and 35.9 KB. One program, one target; only dndm changes."></a></div>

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

One bug is open: a bare hashed route id fails `RouteFromString` on the remote endpoint, and [a test](https://github.com/itohio/dndm/blob/b8259bb5e44db5683152726b0a4d4a08b1909ece/route_hash_test.go#L44) pins it.

## Try it

To run the golden frame tests from a clone of EasyRobot:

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
  b8259bb5e44db5683152726b0a4d4a08b1909ece
cd examples/embedded
make proto
git status --short types
make build
```

`make proto` gives a `types/embedded.pb.go` byte-identical to the committed one, and `make build` builds both programs.

## What is missing

There is no TypeScript client for dndm itself (the example covers payloads, not frames), no `Poll()` for boards with 32 KiB of RAM, and the hashed-route bug is open. The code is in [itohio/dndm](https://github.com/itohio/dndm) and the arm is in [EasyRobot](https://github.com/itohio/EasyRobot).

That is the wire. [What DNDM is and why I built it](/blog/dndm-what-and-why/) tells where the idea came from.

*[← Part 1](/blog/dndm-wire-small-devices/) · Part 2 of 2*
