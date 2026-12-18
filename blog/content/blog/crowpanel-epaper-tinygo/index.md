---
title: "Driving a CrowPanel e-paper from TinyGo"
date: 2026-12-18T02:45:00+02:00
draft: false
slug: crowpanel-epaper-tinygo
description: "How an ESP32-S3 drives a black and white 400 by 300 CrowPanel e-paper in TinyGo: full and partial refresh, a changed-box update and four grey levels."
thumbnail: "thumbnail.png"
codeMaxLines: 40
author: admin
categories:
 - Technology
 - Hardware
tags:
 - TinyGo
 - ESP32-S3
 - E-paper
 - Display
 - CrowPanel
 - UC8179
 - EasyRobot
---

The CrowPanel 4.2 inch e-paper is 400 by 300 pixels, **black and white**, on an ESP32-S3-WROOM-1-N8R8 module. This post is about how I drive it from TinyGo: the full refresh, the fast partial refresh, an update that sends only the box that changed, and the four grey levels. A word on names first. The code calls the grey mode "four-colour", but the panel has no colour: those are four grey levels, made from two bits a pixel, and I call them grey levels from here on.

The code is in [EasyRobot](https://github.com/itohio/EasyRobot) at commit [83bb5b2](https://github.com/itohio/EasyRobot/tree/83bb5b27f17eaa4dcec161525473b37a3385a903): the device is `x/devices/epd/uc8179` and the firmware is `drivers/panel`. The controller is a UC8179.

**What I have and have not seen.** Black and white full, partial and window refreshes ran on the board, once each, on 2026-11-24. The four grey levels have not appeared on the glass: both board runs ended with a 15 s BUSY timeout, so that part of the post is about what the code does, not about what the panel shows.

<div><a href="grey-planes.svg"><img src="grey-planes.svg" width="1100" height="470" loading="lazy" title="Diagram: two bit planes, four tables, one refresh. Tap for full size." alt="Diagram of a four-grey refresh, drawn from the code. A grey image with two bits a pixel is sent as an old plane and a new plane. The controller reads the pair of bits of each pixel, picks one of four tables, and one full refresh plays them. How the levels look on the glass is not known."></a></div>

*Diagram: a four-grey refresh, from the image to the controller. Drawn from the code, not a capture. Tap for full size.*

## The panel and the wiring

The panel is 400 by 300, so a row is 50 bytes and one plane is 15,000 bytes. The pins, from the firmware's README:

| Signal | Pin |
|---|---|
| SCK | GPIO12 |
| MOSI | GPIO11 |
| CS | GPIO45 |
| D/C | GPIO46 |
| RES | GPIO47 |
| BUSY | GPIO48 (high = busy) |
| panel power | GPIO7 |

The SPI clock is 4 MHz by default. The controller's datasheet allows a write cycle of 100 ns, which is 10 MHz, and `SetSPIHz` refuses anything above it. The firmwares still run at 4 MHz.

## Two planes, and what a refresh is

The controller keeps two one-bit planes: the old frame on command `0x10` and the new one on `0x13`, with 1 meaning white. A refresh compares them pixel by pixel and plays a table of drive phases. That is why an update call takes the old frame as well as the new one: you tell the controller what is on the glass.

## Two times, and which one I quote

The firmware reports two different times, and I name which one each number is.

- **BUSY low** is how long the panel's BUSY line stayed low during the refresh. The firmware prints it as `low_ms`.
- **Call time** is the whole firmware call, from the command to the reply, measured on the host's serial clock.

These are from the firmware's README, one run each, 2026-11-24:

| Mode | BUSY low | Call time |
|---|---|---|
| full refresh | 1151 ms | 2.31 s |
| partial, count 1 | 558 ms | 1.64 s |
| window update (80 × 40 box) | 559 ms | 1.75 s |
| full refresh of a text page | 1151 ms | 2.40 s |
| path step, 9 frames | 222 ms | 2.92 s |
| path step, 3 frames | 103 ms | 2.37 s |

Because each is one run, treat them as what I saw once, not as a specification. After four partial updates in a row the next call runs the full body, so a full refresh comes back by itself.

<div><a href="busy-times.svg"><img src="busy-times.svg" width="1100" height="430" loading="lazy" title="Diagram: BUSY low time by refresh mode. Tap for full size." alt="Bar chart of BUSY low time by refresh mode, drawn from the firmware README. Full refresh 1151 milliseconds, partial 558, window update 559, path steps 222 and 103. Two dashed bars, 83 and 63 milliseconds, are a model, not measured on the panel."></a></div>

*Diagram: BUSY low time by mode. Solid bars are one board run each; the dashed bars are a model. Tap for full size.*

## Sending only the box that changed

`UpdateChanged` is the call for when one small thing moves. It compares the rows of the old and the new frame, finds the box of bytes that differ and sends only that box, with the controller's partial window set to it. A 40 by 24 mark costs 240 bytes on the bus instead of two whole planes. The controller still holds the planes of the last update, which would drive those pixels again, so the window also covers the box the last update changed. Frames that do not differ send nothing and return 0.

This is `x/devices/epd/uc8179/partialframe.go`, lines 148 to 174:

```go
func (u *FastUpdater) UpdateChanged(b Boot, d *Device, old, new func(y int, dst []byte)) (refreshLowMs int, err error) {
	if err := u.powerUp(b, d); err != nil {
		return 0, err
	}
	changed := u.diff(old, new)
	if changed.empty() {
		return 0, nil
	}
	win := changed
	if u.ramKnown {
		win = changed.join(u.last)
	} else {
		win = wholeBox
	}
	if win == wholeBox {
		setPTL(0, Width-1, 0, Height-1)
		refreshLowMs, err = d.fastStep(old, new, u.modeTables())
	} else {
		setPTL(int16(win.c0*8), int16(win.c1*8+7), int16(win.y0), int16(win.y1))
		refreshLowMs, err = d.windowStep(old, new, win, u.modeTables())
	}
	u.ramKnown, u.last = err == nil, changed
	if err != nil {
		u.powered = false
	}
	return refreshLowMs, err
}
```

The first update after a power-up, after a failure, or after `Update` writes the whole glass, because the controller's RAM is then unknown. The window-only order follows the datasheet and is checked against a fake bus only. I have not tried it on the glass. What did run on the board is the firmware's `window` pattern, which took 559 ms of BUSY low in one run.

## Fast modes

A mode chooses how many controller frames the drive tables play. This is `x/devices/epd/uc8179/mode.go`, lines 15 to 26, with its own comments:

```go
const (
	// ModeDefault: 12-frame clearing, 3-frame black (the e99beb3e step
	// tables). 297 ms measured; the cleanest trace.
	ModeDefault Mode = iota
	// ModeFast3: 3 frames each way. About 102 ms, 9.7 updates a second.
	ModeFast3
	// ModeFast2: 2 frames each way. About 83 ms, 12 updates a second.
	ModeFast2
	// ModeFast1: 1 frame each way. About 63 ms, 16 updates a second; the
	// faintest drive, so the most ghosting. Not tried on the glass.
	ModeFast1
)
```

The comments give about 102, 83 and 63 ms for the three fast modes, and 9.7, 12 and 16 updates a second. Those come from a model, 43 ms fixed plus 19.8 ms a frame, not from the panel, and the comment on the last one says it is not tried on the glass. The comment on the default mode says 297 ms was measured; the run is not among the records I have, so I quote it as the code's comment. Fewer frames give a fainter drive, and the code's comments say that means more ghosting. I have not measured ghosting. A rate of ten or more updates a second is a model, not something I have seen on this panel.

## Four grey levels

Each pixel gets two bits, one in each plane, and the pair picks one of four tables. The level order is a single table in the code:

```go
var GreyPair = [4][2]byte{
	{1, 1}, // 0 white: WW
	{1, 0}, // 1 light grey: WB
	{0, 1}, // 2 dark grey: BW
	{0, 0}, // 3 black: BB
}
```

The tables are built from a drive: N frames in all, and each grey level drives toward black for D frames and then holds. This is `x/devices/epd/uc8179/grey.go`, lines 14 and 29 for the drive and its default, and lines 63 to 85 for the tables:

```go
type GreyDrive struct{ N, D1, D2, D3 int }

var DefaultGreyDrive = GreyDrive{N: 24, D1: 1, D2: 3, D3: 24}
```

```go
func GreyTables(d GreyDrive) (t [5][42]byte, err error) {
	if d.N < 1 || d.N > 63 {
		return t, ErrGreyDrive
	}
	for _, v := range [3]int{d.D1, d.D2, d.D3} {
		if v < 0 || v > d.N {
			return t, ErrGreyDrive
		}
	}
	idle := [42]byte{0x01, byte(d.N), 0, 0, 0, 1}
	drive := func(v int) [42]byte {
		if v == 0 {
			return idle
		}
		return [42]byte{0x01, 0x40 | byte(v), byte(d.N - v), 0, 0, 1}
	}
	t[0] = idle        // 0x20 VCOM
	t[1] = idle        // 0x21 WW
	t[2] = drive(d.D2) // 0x22 BW
	t[3] = drive(d.D1) // 0x23 WB
	t[4] = drive(d.D3) // 0x24 BB
	return t, nil
}
```

The controller reads each table as 6-byte groups: the header byte `0x01`, up to four phase bytes, and a repeat count of 1. VCOM and the white table run N frames with no drive. Each of the others drives for its D frames and then holds. All five tables play the same N frames, because they run in lockstep on one refresh. N goes from 1 to 63, since the frame count is a 6-bit field.

A full four-grey refresh is `Boot.FourGrey`, in `partialframe.go` at line 355. It checks the tables, then calls `Boot.TableRefresh`, which powers the panel up, restores it, and runs the vendor's full sequence with the five tables and the two planes. `Device.GreyRefresh()` wraps it as the function the demo takes.

This is the part I have not seen work. On the board, the grey runs ended `err busy low_ms=15000`. The other two records I have of four grey are replays on a computer with no board run. So I cannot tell you how long a four-grey refresh takes on the glass, how the levels look, or whether four greys show at all.

## Build it yourself

The numbers in the tables above are from the board runs in the firmware's README. The commands below are what I ran from a clean checkout of the commit: the host tests of the device and the firmware pass, and TinyGo 0.43.0 builds the firmware for the ESP32-S3.

```sh
git clone \
https://github.com/itohio/EasyRobot
cd EasyRobot
git checkout \
83bb5b27f17eaa4dcec161525473b37a3385a903
go test -count=1 \
  ./drivers/panel/... \
  ./x/devices/epd/...
cd drivers/panel
tinygo build \
  -target=target/crowpanel42.json \
  -size=short \
  -o crowpanel.bin \
  ./cmd/crowpanel
```

The build reports 27,447 bytes of flash and 15,576 bytes of RAM. I did not flash it for this post. Flashing, `tinygo flash` with the firmware's `findport.sh`, erases the whole chip, including the factory firmware.

## What I do not know

- How the four grey levels look on this panel, and how long a four-grey refresh takes.
- Ghosting at any mode.
- What frame rate the panel can show. One window update took about half a second of BUSY time, measured once.
- The window-only update order on the glass.

The code is in [EasyRobot](https://github.com/itohio/EasyRobot).
