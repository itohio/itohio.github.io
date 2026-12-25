---
title: "How e-paper works, and how I drive it from TinyGo, part 3: measuring, fast modes and four greys"
date: 2026-12-25T18:03:00+02:00
draft: false
slug: crowpanel-epaper-tinygo-part-3
description: "The times below are BUSY low: how long the panel's BUSY line stays low during a refresh, which the firmware prints as `low_ms`."
thumbnail: "thumbnail.png"
codeMaxLines: 20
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

*[← Part 2: cleaning, the fast refresh and the code](/blog/crowpanel-epaper-tinygo-part-2/) · Part 3 of 3*

This is part 3 of the e-paper post; parts 1 and 2 cover the theory, the cleaning and the TinyGo code.

## BUSY time, and the whole call

The times below are BUSY low: how long the panel's BUSY line stays low during a refresh, which the firmware prints as `low_ms`. The whole firmware call, from the command to the reply on the host's serial clock, takes longer: 2.31 s for the full refresh and 2.37 s for the 3-frame step. So I quote BUSY time throughout.

On the board a full refresh holds BUSY low for 1151 ms, a partial update for 558 ms, a window update of an 80 by 40 box for 559 ms, and a path step for 222 ms at 9 frames and 103 ms at 3. Treat them as what the board did for me, not as a specification. After four partial updates in a row the next call runs the full body, so a full refresh comes back by itself. The controller keeps the old and the new frame as two planes (command `0x10` and `0x13`), which is why an update call takes the old frame as well as the new one.

<div><a href="busy-times.svg"><img src="busy-times.svg" width="1100" height="430" loading="lazy" title="Diagram: BUSY low time by mode. Tap for full size." alt="Bar chart of BUSY low time by refresh mode. Full refresh 1151 milliseconds, partial 558, window update 559, path steps 222 and 103, fast mode 2 99 and fast mode 1 79."></a></div>

## Sending only the box that changed

`UpdateChanged` is the call for when one small thing moves. It compares the rows of the old and the new frame, finds the box of bytes that differ and sends only that box, with the controller's partial window set to it. A 40 by 24 mark costs 240 bytes on the bus instead of two whole planes. The controller still holds the planes of the last update, which would drive those pixels again, so the window also covers the box the last update changed. Frames that do not differ send nothing and return 0.

The first update after a power-up, after a failure, or after `Update` writes the whole glass, because the controller's RAM is then unknown. The window-only order follows the datasheet. The firmware's `window` pattern updates a box of 80 by 40 pixels, with 559 ms of BUSY low.

## Fast modes

A mode chooses how many controller frames the drive tables play. The default is 12 frames of clearing and 3 of black, and holds BUSY low for 297 ms. A whole step takes about half a second, and it is the mode my desk panel runs.

The three faster modes hold BUSY low for 119, 99 and 79 ms, and the whole update call takes 185, 165 and 145 ms. The fastest is 6.9 updates a second. Fewer frames give a fainter drive, which means more ghosting.

![Animated picture of my desk e-paper panel: a list of status lines on one side and a graph on the other, redrawing in place in the default fast mode, and now and then a full flash to black and back to white](roster-panel.gif "Animation: my desk panel redrawing the roster graph in the default fast mode, about half a second a step.")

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

The tables are built from a drive: N frames in all, and each grey level drives toward black for D frames and then holds. This is `x/devices/epd/uc8179/grey.go`, lines 14 and 29:

```go
type GreyDrive struct{ N, D1, D2, D3 int }

var DefaultGreyDrive = GreyDrive{N: 24, D1: 1, D2: 3, D3: 24}
```

The code builds five tables from it. VCOM and the white table run N frames with no drive, and each of the others drives for its D frames and then holds. All five play the same N frames, because they run in lockstep on one refresh.

A full four-grey refresh is `Boot.FourGrey`, in `partialframe.go` at line 355. It checks the tables, then calls `Boot.TableRefresh`, which powers the panel up, restores it, and runs the vendor's full sequence with the five tables and the two planes. `Device.GreyRefresh()` wraps it as the function the demo takes.

The demo's picture scene, the Earthrise, shows four grey levels on the panel. A wrong table header byte leaves BUSY high until a 15 second timeout; with the header byte `0x01` the greys appear.

## Build it yourself

The commands below run the host tests of the device and the firmware, and build the firmware for the ESP32-S3 with TinyGo 0.43.0.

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

Flashing it, with `tinygo flash` and the firmware's `findport.sh`, erases the whole chip, including the factory firmware.

The code is in [EasyRobot](https://github.com/itohio/EasyRobot).

## What the panel is for

This panel is the desk display of my AI agent team. abugaga runs agents on my projects, and the panel shows what each of them is doing. Fast refresh is what lets it redraw as they work. How the agents get their work done is a post of its own.

*[← Part 2: cleaning, the fast refresh and the code](/blog/crowpanel-epaper-tinygo-part-2/) · Part 3 of 3*
