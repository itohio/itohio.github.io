---
title: "DNDM on the wire: one frame byte by byte, and small devices"
date: 2026-12-18T04:30:00+02:00
draft: false
slug: dndm-wire-small-devices
description: "A DNDM frame byte by byte, how a TinyGo board speaks it through the edge package, what cut an RP2040 image by 45.6 percent, and the bugs the work found."
thumbnail: "thumbnail.png"
codeMaxLines: 25
author: admin
categories:
 - Technology
 - Robotics
tags:
 - DNDM
 - Go
 - TinyGo
 - RP2040
 - Robotics
 - Networking
 - Pub/Sub
---

DNDM, Decentralized Named Data Messaging, is a Go library ([itohio/dndm](https://github.com/itohio/dndm)) that has to run on a small chip as well as on a laptop. This post is about the part that decides whether it can: the bytes it puts on a wire, and the code a microcontroller needs to speak them. It covers one frame byte by byte, the `edge` package that lets a TinyGo board publish and subscribe with no Router, how the arm's image shrank on an RP2040 as DNDM lost weight, a SAMD21 attempt that did not fit, and five bugs the work found, each with a failing test and its fix.

The limits first, because they matter. Everything here is a host test or a TinyGo build size. Nothing in this post ran on a chip. Every dndm commit I name is on dndm's `main`, and I read the code at [455b147](https://github.com/itohio/dndm/commit/455b147bc9fb8ba09ae3c35f72ade866463660bf).

## One frame, byte by byte

A frame is a big-endian preamble followed by a body. The preamble is a 4-byte magic number and a 4-byte body length. The body is a 4-byte header length, the encoded `types.Header`, a 4-byte message length and the encoded message. That is the package comment of `codec` ([codec/codec.go:1-10](https://github.com/itohio/dndm/blob/455b147bc9fb8ba09ae3c35f72ade866463660bf/codec/codec.go#L1-L10)). The constants sit a little lower:

```go
// Size of the preamble: 4 bytes magic number, 4 bytes total message size, 4 bytes header size, 4 bytes message size
const PreambleSize = 4 + 4 + 4 + 4
const MagicNumber = 0xFADABEDA
const MagicNumberHeaderless = 0xCEBAFE4A

// DefaultMaxFrameSize caps the body of one stream frame read by ReadMessage.
const DefaultMaxFrameSize = 4 << 20

// minFrameBody is the smallest valid body: a 4-byte header length and a 4-byte message length.
const minFrameBody = 4 + 4

// maxHeaderSize caps the encoded types.Header inside a frame body.
const maxHeaderSize = 2048
```

`PreambleSize` counts the 16 bytes of lengths and magic that every frame carries. A reader refuses a body shorter than 8 bytes (`minFrameBody`), longer than 4 MiB by default (`DefaultMaxFrameSize`), and a header longer than 2,048 bytes (`maxHeaderSize`). The block also holds `MagicNumberHeaderless`, a second magic number that this post does not use.

The writer, `AppendMessageTo` ([codec/codec.go:124-160](https://github.com/itohio/dndm/blob/455b147bc9fb8ba09ae3c35f72ade866463660bf/codec/codec.go#L124-L160)), puts the first three fields down in this order (lines 140-144):

```go
	// Write magic header and total message size
	buf = binary.BigEndian.AppendUint32(buf, MagicNumber)
	buf = binary.BigEndian.AppendUint32(buf, uint32(hSize+mSize+4+4))
	// Write header size
	buf = binary.BigEndian.AppendUint32(buf, uint32(hSize))
```

Then it marshals the header, writes the message length at line 153 and marshals the message.

The header is a protobuf message, [header.proto:24-31](https://github.com/itohio/dndm/blob/455b147bc9fb8ba09ae3c35f72ade866463660bf/proto/types/core/header.proto#L24-L31), with these fields:

- `receive_timestamp` = 1, which a remote should not set: the receiver overwrites it on arrival;
- `timestamp` = 2;
- `type` = 3, an enum where `MESSAGE` = 1;
- `want_result` = 4;
- `signature` = 5;
- `route` = 6, a string.

The example payload is the arm's `ManipulatorState` ([manipulator.proto:87-91](https://github.com/itohio/EasyRobot/blob/a44a3ac6/proto/types/control/manipulator.proto#L87-L91) in EasyRobot at a44a3ac6): `joint_angles` = 1 and `joint_velocities` = 2, both repeated floats, and `timestamp` = 3, an int64.

<div><a href="frame.svg"><img src="frame.svg" width="1100" height="450" loading="lazy" title="Diagram: one DNDM frame, byte by byte. Tap for full size." alt="Diagram of an example DNDM frame of 119 bytes, drawn from the bytes of the test that pins it, with the header timestamp fixed. A 4-byte magic number, a 4-byte body length of 111 and a 4-byte header length of 69 come first. The 69-byte header holds a 6-byte timestamp, a 2-byte type, a 2-byte route tag and length, and 59 bytes of route text. A 4-byte message length of 34 and the 34-byte message follow, two float fields and a timestamp."></a></div>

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

The body length, 111, is 4 + 69 + 4 + 34. A test in EasyRobot pins this frame: `TestManipulatorStateGoldenFrame` ([drivers/manipulator/link/golden_test.go:68](https://github.com/itohio/EasyRobot/blob/176a2dace31a09641c6a79b3c0051448f8c7e73e/drivers/manipulator/link/golden_test.go#L68)). Its bytes are in `goldenSections` ([lines 32-44](https://github.com/itohio/EasyRobot/blob/176a2dace31a09641c6a79b3c0051448f8c7e73e/drivers/manipulator/link/golden_test.go#L32-L44)), one hex row per field. The test encodes a `ManipulatorState` with `codec.AppendMessageTo`, the encoder the arm's send path ends in, from dndm 455b147 (EasyRobot's `go.mod` requires it), with a fixed header: timestamp 1234567890, type `MESSAGE` and the route `easyrobot.manipulator.planar`. It compares the result with those rows.

The example fixes the header timestamp. The arm stamps each frame it sends with the time in nanoseconds, which is a 9-byte varint where the example's 1234567890 takes 5. So a real frame is 123 bytes, with header length 73 and body length 115, and it differs on every send. Every other byte is the same. A second test, `TestTheArmSendsTheGoldenFrame` ([line 107](https://github.com/itohio/EasyRobot/blob/176a2dace31a09641c6a79b3c0051448f8c7e73e/drivers/manipulator/link/golden_test.go#L107)), sends the same state through the arm's `link.Open` and checks that the real frame is 123 bytes ([lines 133-135](https://github.com/itohio/EasyRobot/blob/176a2dace31a09641c6a79b3c0051448f8c7e73e/drivers/manipulator/link/golden_test.go#L133-L135)), that its header timestamp field is 10 bytes ([lines 136-138](https://github.com/itohio/EasyRobot/blob/176a2dace31a09641c6a79b3c0051448f8c7e73e/drivers/manipulator/link/golden_test.go#L136-L138)), and that it equals the golden frame once the header timestamp is masked ([lines 151-153](https://github.com/itohio/EasyRobot/blob/176a2dace31a09641c6a79b3c0051448f8c7e73e/drivers/manipulator/link/golden_test.go#L151-L153)). The arm does not send exactly these 119 bytes, then: it sends this frame with a different timestamp.

To run both tests from a clean clone:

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

Both print `--- PASS`.

The route is `MessageName@path`, written by `routeString` ([route.go:71-73](https://github.com/itohio/dndm/blob/455b147bc9fb8ba09ae3c35f72ade866463660bf/route.go#L71-L73)): `types.control.ManipulatorState@easyrobot.manipulator.planar`. That is an example route; the arm firmware uses `easyrobot.manipulator.raw`. The route text is 59 of the 119 bytes, and a hashed route, `prefix#hash`, is the shorter id. The hasher is handed in since [05a8152](https://github.com/itohio/dndm/commit/05a81521f8f5c2cf9e1c9602c6d7716d6b1b6de2).

The frame has no checksum. There is no CRC in `codec`, and a search for `crc` or `checksum` in `codec` and `network/stream` at 455b147 finds nothing. A reader finds a frame by the magic number and the length checks. When the magic is wrong or the length is out of range, `FrameReader.Next` ([codec/frame_reader.go:79](https://github.com/itohio/dndm/blob/455b147bc9fb8ba09ae3c35f72ade866463660bf/codec/frame_reader.go#L79)) drops to `resync`, which searches for the next magic. That came in [d4f96ce](https://github.com/itohio/dndm/commit/d4f96cea442660487ff4eb4ace62067192e87bcb), and it is the first bug in the list at the end.

## A small device on the wire: edge

The `edge` package ([3e72789](https://github.com/itohio/dndm/commit/3e7278965eb5b1d23b09bc7417b8d26021cbc3c4), plus the plan conditions in [17f9537](https://github.com/itohio/dndm/commit/17f9537831559153c8fd3941d9194823e5ba489c)) connects a small device, such as a microcontroller on a serial line, to a DNDM host with no Router, no Container and no typed-bus converters on the device. A `Node` is a remote endpoint over a plain stream on one link. The host side does not change: a Router with a remote endpoint on the other end of the line sees the device as any other remote peer. `Publish` and `Subscribe` register typed routes. `Out.Send` never waits, and `In` delivers what the host sends.

<div><a href="edge.svg"><img src="edge.svg" width="1100" height="330" loading="lazy" title="Diagram: a device on the DNDM wire through edge. Tap for full size." alt="Diagram of a host and a small device joined by a plain stream. The host has a Router and a remote endpoint. The device has an edge Node, a remote endpoint over the stream with no Router, holding one Out for the state and two Ins for the target and the config. State travels from device to host, target and config from host to device."></a></div>

*Diagram: the host, the line and the device. Drawn from the package documentation, not a capture. Tap for full size.*

This is the example from the package comment ([edge/doc.go:15-34](https://github.com/itohio/dndm/blob/455b147bc9fb8ba09ae3c35f72ade866463660bf/edge/doc.go#L15-L34); I removed the leading `//` and tab of the comment):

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

It is a documentation example, not a tested program: `handleConfig`, `handleTarget` and `updateMotion` are placeholders. The arm firmware, `drivers/manipulator` in [EasyRobot](https://github.com/itohio/EasyRobot), does run on `dndm/edge` at [f6077097](https://github.com/itohio/EasyRobot/commit/f60770979f680fec20df58aa8dd35ee1bb743701), and that one is a real program. `Open` ([drivers/manipulator/link/open.go:24-39](https://github.com/itohio/EasyRobot/blob/f60770979f680fec20df58aa8dd35ee1bb743701/drivers/manipulator/link/open.go#L24-L39)) calls `edge.New`, `edge.Publish` for `ManipulatorState` on the path, and `edge.Subscribe` for the path plus `.config` and the path plus `.target`. `main.go` calls it over `devices.NewBlockingSerial(uart)` ([line 123](https://github.com/itohio/EasyRobot/blob/f60770979f680fec20df58aa8dd35ee1bb743701/drivers/manipulator/main.go#L123)) and sends the state at [line 163](https://github.com/itohio/EasyRobot/blob/f60770979f680fec20df58aa8dd35ee1bb743701/drivers/manipulator/main.go#L163), ignoring `edge.ErrNoInterest`. There is no Router in it: `tinygo list -target=xiao-rp2040 -deps ./drivers/manipulator` lists, of dndm, only `errors`, the root package, `types/core`, `network`, `types/p2p`, `endpoint/remote`, `codec`, `network/stream` and `edge`, and no `x/bus`. Its build size is the first of the size tables below.

What the package exports, in short ([edge/edge.go](https://github.com/itohio/dndm/blob/455b147bc9fb8ba09ae3c35f72ade866463660bf/edge/edge.go), 191 lines):

- `New(link io.ReadWriter, self string, opts ...Option) *Node`, with the options `WithConn` and `WithTTL`;
- `Run(ctx)` and `Close()`;
- `Publish[T]` giving an `*Out[T]` with `Send`, and `Subscribe[T]` giving an `*In[T]` with `C()` and `Recv(ctx)`;
- four errors: `ErrNoInterest` (a `Send` before the host has subscribed), `ErrTooFast` (the link is behind), `ErrClosed` and `ErrRunning`.

[17f9537](https://github.com/itohio/dndm/commit/17f9537831559153c8fd3941d9194823e5ba489c) made a second `Run` while one runs return `ErrRunning` at once, and a `Run` after `Close` return `ErrClosed`; `TestSecondRunAndRunAfterCloseReturnErrors` covers both. It also added `SetTTL` to the remote endpoint: it refuses 1 ms or less with `ErrBadArgument` and refuses a call after `Init` with `ErrAlreadyInitialized`. The default registration TTL is one minute. `WithConn(conn)` makes a node use `conn` instead of a plain stream over its link, and `TestWithConnReplacesTheLink` passes a link that fails the test if it is touched.

Three places differ from my first sketch of the edge. `C()` carries `proto.Message`, not `T`, because a typed channel costs a converter goroutine per route; `Recv` is typed. `New` starts the link reader, because `Publish` needs the initialised endpoint, and `Run` only waits. And `SetTTL` was added to the remote endpoint. `Poll()`, a read from the caller's own loop with no reader goroutine, and `Recv(dst)` are not in the package. I put them off.

What I measured, on the host's Go runtime, with the tests at 3e72789 and again at 455b147:

- `TestSendAllocatesNoMoreThanEncoding`: 0 allocations per state sent, and encoding alone is 0;
- `TestReceiveAllocatesNoMoreThanTheStreamRead`: 4 per target received, the same as the plain stream's own read;
- `TestEdgeGoroutines`: 4 goroutines started by the edge with the host subscribed to one route and publishing one. They are the link reader, the TTL renewal timer, one forwarder for the host's interest and one watchdog for the host's intent;
- `go test -race -count=20 ./edge/` passes at 455b147.

So only `Out.Send` allocates nothing; receiving costs 4 allocations, and the edge is not goroutine-free. On a TinyGo target, no goroutine count was measured, and TinyGo's `-print-stacks` does not size the goroutines it lists.

## How big it is

There are four size tables below, and each is a different program or target. Do not compare rows across tables. The sizes are what TinyGo 0.43.0 (Go 1.27.2) prints with `-size`: flash, and static RAM (data and bss), with no heap or stacks. The first table is the arm as pushed, and you can rebuild it. The other three are history: scratch builds of pushed dndm commits.

### The arm as pushed, from a clean clone

The arm firmware at EasyRobot f6077097, which requires dndm 455b147 in its `go.mod`, built for `xiao-rp2040`:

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

With TinyGo 0.43.0 (Go 1.27.2, LLVM 22.1.4) on darwin/arm64 the build prints `code 451044 data 8728 bss 25028 | flash 459772 ram 33756`, and the `.uf2` has the MD5 `f9be50f17bfc315b67cac687cd76c1a7`. There is no `go.work` in the clone, and a second build gave the same sizes and the same MD5. This is an image size: the arm has not run on a board, and there is no SAMD21 build of it. The rows below are not comparable with this one, because they are other EasyRobot trees and other dndm commits.

### History: the arm stand-in on an RP2040, one dndm step at a time

The program is EasyRobot's `drivers/manipulator`, built for `waveshare-rp2040-zero` with `-size full`, through a scratch `go.work` in a copy of EasyRobot. That board is a stand-in for the XIAO RP2040, not the arm's own target. Only dndm changes between rows. These are builds over pushed dndm commits, not builds of a pushed EasyRobot tree.

<div><a href="sizes.svg"><img src="sizes.svg" width="1100" height="400" loading="lazy" title="Diagram: the arm image on an RP2040 after each dndm change. Tap for full size." alt="Bar chart drawn from TinyGo size output. Flash falls from 894.6 KB to 790.3, 536.7 and 486.5 KB over four dndm commits, and static RAM falls from 115.3 KB to 58.8, 35.9 and 35.9 KB. One program, one target; only dndm changes."></a></div>

*Diagram: flash and static RAM of one program at four dndm commits. Drawn from the size output, not a capture. Tap for full size.*

| Step (dndm commit) | Flash B | RAM B |
|---|---|---|
| start ([adf255a](https://github.com/itohio/dndm/commit/adf255a29b34d90e63d4687223ae9522ef158333)) | 894,596 | 115,296 |
| mocks out of the root package ([8febd1a](https://github.com/itohio/dndm/commit/8febd1a3440f7bf61327711e79cda91a962b2a21)) | 790,292 | 58,808 |
| logging opt-in ([019b651](https://github.com/itohio/dndm/commit/019b651871d4d87a23ca22a5c5570eb173e3183e)) | 536,660 | 35,948 |
| route hash opt-in ([05a8152](https://github.com/itohio/dndm/commit/05a81521f8f5c2cf9e1c9602c6d7716d6b1b6de2)) | 486,452 | 35,892 |

The mocks row was measured twice, with two slightly different stand-ins: 790,292 and 58,808, and 790,164 and 58,680. The chain total uses the first. The logging step uses the second, 790,164 to 536,660, because its before and after come from the same build set.

| Step | Flash saved | RAM saved |
|---|---|---|
| Mocks | 104,304 | 56,488 |
| Logging | 253,504 | 22,732 |
| Hash | 50,208 | 56 |
| Start to hash | 408,144 (45.6%) | 79,404 (68.9%) |

The arithmetic is mine, on the rows above. Why was the start so big? An analysis I did before the changes, with a program that makes only the arm's dndm calls, found dndm's own ten packages at 45,303 B of flash and 4,552 B of RAM, and the rest in what they pull in. These are rounded estimates, and the rows above are the measured effects:

- `log/slog` with its JSON writer and `unicode`: about 260 KB of flash and 23 KB of RAM;
- `testify/mock`, through mock files in the root package: about 180 KB and 78 KB;
- `crypto/sha1` with the crypto it drags in: about 63 KB.

The weight came in one commit, [c5f0ffa](https://github.com/itohio/dndm/commit/c5f0ffaee1ee4a6efad0e2f0127902b6884a36b1) on 2024-04-22, "add: more tests.", which put the mocks into the main package: +154 KB of flash and +57 KB of RAM, by the same analysis. And dndm did not compile for a 32-bit chip until [5e2532a](https://github.com/itohio/dndm/commit/5e2532a9dfbf3c3f306d1dd4cd6cbc45c39648ae) on 2026-11-09: `codec/codec.go:96` overflowed `int` with `MagicNumber`.

### History: the real arm firmware, per-message steps

For these, the program is the real arm firmware for `xiao-rp2040`, `-size full ./drivers/manipulator`, from EasyRobot a44a3ac6 through a scratch `go.work`. Each step makes the per-message path cheaper on the host and the image a little bigger:

| Step (dndm commit) | Flash B | RAM B |
|---|---|---|
| H2, `handleMsg` tries the send first ([159f8eb](https://github.com/itohio/dndm/commit/159f8eb031ae1f2408ca54e88c8a9a139f94599a)) | 502,320 | 36,144 |
| H4, `EncodeMessage` header from a pool ([9d4af27](https://github.com/itohio/dndm/commit/9d4af2732fb44c0483cbf7e872045b16eae7a1d1)) | 502,460 | 36,164 |
| H7, one-intent `Send` inline ([3eeb931](https://github.com/itohio/dndm/commit/3eeb9311ad30955a989c47a7813f34f681c1b717)) | 502,748 | 36,164 |

The host numbers behind them come from the commit subjects. H2: `handleMsg` allocated 7 per received message and must allocate none when the channel has room (test [a41e788](https://github.com/itohio/dndm/commit/a41e788cdfb28008a736e15dda3de640909cd7a4), fix [159f8eb](https://github.com/itohio/dndm/commit/159f8eb031ae1f2408ca54e88c8a9a139f94599a)). H4: `EncodeMessage` allocated 1 per frame, the header, and must allocate none (test [a51783c](https://github.com/itohio/dndm/commit/a51783ccf23c1771288639d6dd8f58d556dc7234), fix [9d4af27](https://github.com/itohio/dndm/commit/9d4af2732fb44c0483cbf7e872045b16eae7a1d1)). H7: `FanOutIntent.Send` with one intent allocated 4 and ran it on a new goroutine, and must do neither (test [c1e5d52](https://github.com/itohio/dndm/commit/c1e5d52888ecdf39474128956fa737e962f8022a), fix [3eeb931](https://github.com/itohio/dndm/commit/3eeb9311ad30955a989c47a7813f34f681c1b717)). The image grew 428 B of flash and 20 B of RAM from the H2 row to the H7 row. The arm firmware was not measured for resync, TTL, the init guard or the narrower `x/bus`.

### History: the edge, with no Router

These are probe programs: one link, a state route out, and a config and a target route in. There are no servos and no motion code. The target is `xiao-rp2040` or `waveshare-rp2040-zero`, `-size short`.

- `edgep4`, the hand assembly, dndm [05a8152](https://github.com/itohio/dndm/commit/05a81521f8f5c2cf9e1c9602c6d7716d6b1b6de2), EasyRobot 26383053, waveshare-rp2040-zero: 420,320 B flash, 32,652 B RAM;
- `edgep4`, same source, dndm [3e72789](https://github.com/itohio/dndm/commit/3e7278965eb5b1d23b09bc7417b8d26021cbc3c4), EasyRobot a44a3ac6, xiao-rp2040: 426,900 and 32,760;
- `edge1`, through `dndm/edge`, dndm 3e72789, a44a3ac6, xiao-rp2040: 427,096 and 32,764;
- `edge1`, after the plan conditions, dndm [17f9537](https://github.com/itohio/dndm/commit/17f9537831559153c8fd3941d9194823e5ba489c), a44a3ac6, xiao-rp2040: 427,672 and 32,772.

Three readings. On the same dndm and target, the edge package costs +196 B of flash and +4 B of RAM over the hand assembly. `edgep4` grew by 6,580 B of flash and 108 B of RAM from 05a8152 to 3e72789, which covers resync, TTL renewal, the init guard, the narrow `x/bus`, H2, H4, H7 and the two close fixes; I did not split it per change. And `edgep4` is the same size, 426,900 and 32,760, on both RP2040 targets.

These probes are scratch programs kept outside the repositories, and so are the builds of the two history tables above: none of them has a command here. The pushed arm above is the build you can rerun.

## The SAMD21 attempt

The XIAO SAMD21 has 248 KiB of flash (a 253,948 B region) and 32 KiB of RAM. Its flash can be made to fit, in scratch builds on the real `-target=xiao`:

- the arm's three messages with standard protobuf: 309,396 B of flash, and it does not link, "flash overflowed by 55444 bytes";
- the same messages with protobuf-go-lite v0.19.0: 64,300 B, and it links;
- the arm plus dndm 05a8152, lite types, a generated `MessageName()`: 263,196 B, 9,248 B over;
- the same with two trims, one that registers no mesh types and one that gives a `Peer` no `net/url`: 232,236 B, links, 21,712 B spare;
- the edge assembly with lite types: 165,408 B of flash and 8,964 B of RAM, links.

What did not fit is RAM. On the router path, the live heap after GC was 56,480 to 61,152 B over 4 samples, from TinyGo's own accounting in a 64-bit host process, against a heap region of 23,016 B on the real image. The edge assembly's live heap was 36,512 B with the host not pinging, and 41 to 45 KB while the host pings every 3 s, against a heap region of about 23 KB. Both figures come from a 64-bit host, not the chip, and the verdicts of the two analyses were "no safe fit" and "does not fit". Goroutines cost heap too: TinyGo gives each a 2,048 B stack from the same heap, and the router path had 21 goroutines as written and 10 after four cuts.

So DNDM and the edge are not supported on the SAMD21, and nothing here ran there. I chose the RP2040 for the arm, and the SAMD21 split stays documented for later. It would need a `Poll()` with fixed buffers and no reader goroutine, and a lite-types split for flash; neither is built.

There was one correction on the way. My first sketch of the edge said the goroutine per `Send` and the 21 goroutines belonged to DNDM's core, and proposed a new edge runtime. The second sketch showed they belong to the Router layer: `Router`, `IntentRouter`, `FanOutIntent`, `FanInInterest`, `Container` and the `x/bus` converters. A `remote.Endpoint` plus a `Linker` plus `LocalIntent` and `LocalInterest` on a plain stream already assemble without a Router. On the host, the first sketch's best case ran 11 process goroutines and 203 mallocs per second at 10 Hz; the plain assembly ran 6 and 164; and the plain assembly with four dndm changes ran 4 and 96. The first sketch also said a TTL of 0 meant no renewal was needed, which was wrong: the wrappers sent a 1-minute TTL that nothing renewed.

## Bugs the work found

| Bug | Test commit | Fix |
|---|---|---|
| One bad byte ended the stream | [0aced25](https://github.com/itohio/dndm/commit/0aced25c728f2a1354921dfb6d21fe11a52fdbdc) | [d4f96ce](https://github.com/itohio/dndm/commit/d4f96cea442660487ff4eb4ace62067192e87bcb) |
| An idle route died after its TTL | [a18fc27](https://github.com/itohio/dndm/commit/a18fc276895b2adc6144c848e9c723f36c8ede4d) | [575f8b9](https://github.com/itohio/dndm/commit/575f8b9e0cc457e47e7764ccc9ee51bf3bc5b398) |
| A second `Init` started a second reader | [ea29df3](https://github.com/itohio/dndm/commit/ea29df3c716a3a491d369ae4752012de65c0ce0f) | [1b21be0](https://github.com/itohio/dndm/commit/1b21be05f634bd48661806c62ce6c67e75770661) |
| A `Container` hung on a closed link | [a826c18](https://github.com/itohio/dndm/commit/a826c18715b5ccea5a8ca141c7c31cc1c80e2a06) | [2d49af6](https://github.com/itohio/dndm/commit/2d49af6cf25a663f3d6f3fd006bb7545d9ecee54) |
| A closed `Stream` still wrote | [691f30d](https://github.com/itohio/dndm/commit/691f30dd9e0357f50a4c43b8682b00694a1ac249) | [54707d9](https://github.com/itohio/dndm/commit/54707d9531c047031a28cb82804855f4a5cf5799) |

For each, I ran the named test at the test commit and at the fix, in a clean extract of each commit: it fails at the first and passes at the second.

- **The codec could not resync.** `TestFrameReaderSkipsGarbageBetweenFrames` feeds garbage between frames. The fix is `FrameReader`, described above.
- **Idle routes died.** Each registration asked for 1 minute and nothing renewed it. On the host, a config sent after 1 m 15 s idle got "no interest" and the edge received none; with the TTL off the send succeeded and the edge received it. `TestIdleRouteSurvivesItsTTL` is the failing test. I did not take my first sketch's "TTL 0 by default". The fix renews each registration at half its TTL, so a registration is sent twice per TTL, one renewal can be lost, and a peer that is gone stops renewing and still expires after one TTL. [2262b05](https://github.com/itohio/dndm/commit/2262b0536b64d444d48ddd36655aff320c0dc1b4) pins it with `TestRenewalsComeAtLeastTwicePerTTL`. The constants:

```go
const (
	// DefaultRegistrationTTL is the time to live a local registration asks the peer to
	// give it, unless SetTTL changes it: the peer drops the route when it hears nothing on
	// it for this long. The endpoint keeps its registrations alive by re-sending them (see
	// renewDivisor).
	DefaultRegistrationTTL = time.Minute

	// renewDivisor sets how often registrations are renewed: every registration TTL /
	// renewDivisor. With 2 a registration is sent twice per TTL, so one renewal that is
	// lost or late still leaves a second one before the peer expires the route. A peer
	// that is gone stops renewing, so its routes still expire after one TTL.
	renewDivisor = 2
```

- **A second `Init`.** A second `Init` on an endpoint started a second reader on the same stream. A RAM test harness showed two readers, `bad frame: magic` errors and a race report. `TestEndpoint_SecondInitFailsAndStartsNoReader` fails; the fix returns `ErrAlreadyInitialized`.
- **A hung `Container`.** An endpoint inside a `Container` hung when its link closed, because the close callback waited for its own reader: the edge interop test hung in cleanup. `TestEndpointInAContainer_CloseAfterTheLineGoesDownReturns` fails after 2 s at [a826c18](https://github.com/itohio/dndm/commit/a826c18715b5ccea5a8ca141c7c31cc1c80e2a06); the fix makes the callback forget the endpoint instead of closing it again. That test commit also carries the edge package, by mistake.
- **A closed `Stream` wrote.** On a stuck link `Close` hung, found by the edge stalled-link test. `TestStream_WriteAfterCloseDoesNotTouchTheLink` fails; the fix returns `ErrClosed` without touching the link.

One bug is still open: a bare hashed route id fails `RouteFromString` on the remote endpoint. `TestHashedRouteBareIDFailsRouteFromString` ([route_hash_test.go:44](https://github.com/itohio/dndm/blob/455b147bc9fb8ba09ae3c35f72ade866463660bf/route_hash_test.go#L44)) pins it, and it is not fixed.

## Try it

From a clone, at the commit this post was read at:

```sh
git clone \
  https://github.com/itohio/dndm
cd dndm
git checkout \
  455b147bc9fb8ba09ae3c35f72ade866463660bf
go test -count=1 -v \
  -run 'Allocates|Goroutines' \
  ./edge/
```

It prints the allocation and goroutine lines above. To see a bug test fail and then pass, check out its test commit and run it, then its fix, from the same clone:

```sh
git checkout \
  691f30dd9e0357f50a4c43b8682b00694a1ac249
go test -count=1 \
  -run WriteAfterClose \
  ./network/stream
git checkout \
  54707d9531c047031a28cb82804855f4a5cf5799
go test -count=1 \
  -run WriteAfterClose \
  ./network/stream
```

The first run fails and the second passes. The arm's size is the build in "How big it is", from a clean clone of EasyRobot. The history tables have no command.

## What is next

Not built yet: `Poll()` for boards with 32 KiB of RAM, and the open hashed-route bug. The arm runs on `dndm/edge` in the source, and it has not run on a board. The code is in [itohio/dndm](https://github.com/itohio/dndm) and the arm is in [EasyRobot](https://github.com/itohio/EasyRobot).
