---
title: "How e-paper works, and how I drive it from TinyGo"
date: 2026-12-23T10:05:00+02:00
draft: false
slug: crowpanel-epaper-tinygo
description: "How e-paper particles, waveforms and greys work, why the screen needs cleaning, and how TinyGo drives a CrowPanel 4.2 inch with fast refresh and four greys."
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

A full refresh of my e-paper panel keeps the BUSY line low for about 1.15 seconds and drives every pixel through black and white on the way to the picture. A short step update on the same panel keeps it low for about a tenth of a second, and it can leave faint traces of whatever was there before. I wanted to know why those two behave so differently, then to make the fast one fast enough to be useful, and the slow one give me four greys instead of two. This post is how I got there, and the TinyGo code that does it.

The panel is a CrowPanel 4.2 inch e-paper, 400 by 300 pixels, **black and white**, on an ESP32-S3-WROOM-1-N8R8 module, with a UC8179 controller. A word on names first. The code calls the grey mode "four-colour", but the panel has no colour: those are four grey levels, made from two bits a pixel, and I call them grey levels from here on.

The code is in [EasyRobot](https://github.com/itohio/EasyRobot) ([the tree](https://github.com/itohio/EasyRobot/tree/83bb5b27f17eaa4dcec161525473b37a3385a903)): the device is `x/devices/epd/uc8179` and the firmware is `drivers/panel`.

The four-grey path is also in the panel firmware [on main](https://github.com/itohio/EasyRobot/tree/18a923ae). The `uc8179` code below is that path in the device package, with the same drive values.

## How an e-paper pixel works

An E Ink film is millions of microcapsules, each about as wide as a human hair. Each holds white and black particles in a clear fluid, and the two kinds carry opposite charge ([E Ink, how it works](https://www.eink.com/tech/detail/How_it_works)). A field of one sign pulls one colour of particle to the top, where the viewer sees it, and the opposite sign pulls the other. I leave the signs out on purpose: the sources I read disagree on which pigment is positive. What matters is that the two kinds move in opposite directions.

Under the capsules sits a back electrode for every pixel, and over them a transparent front electrode. The first paper on this, Comiskey and colleagues in [Nature, 1998](https://www.nature.com/articles/28349), drew exactly that: a layer of capsules between a transparent top electrode and a bottom one. Today E Ink also makes a version with microcups, open cups of fluid sealed on top, so I do not know which one my glass has. On my board the pixels are addressed by an active-matrix back plane and the controller's source and gate drivers.

<div><a href="epaper-cell.svg"><img src="epaper-cell.svg" width="1100" height="600" loading="lazy" title="Animation: one capsule, driven all the way, left alone, and stopped half way. Tap for full size." alt="Animation of one e-paper microcapsule with black and white particles and a viewer on top. Voltage one way brings the white ones up and they stay with no voltage. Switched off half way the other way, the particles hang in the fluid and the pixel is grey. More voltage brings the black ones up."></a></div>

Three things in that picture matter for everything that follows.

**The image stays with no power.** The 1998 paper saw an image stored for several months with no field at all, and called persistent display with zero power consumption the point of electronic paper. Holding the picture needs no power.

**The particles are slow.** They move through a viscous fluid, so drag balances the electric force and they creep at a steady speed. The 1998 paper shows the trade that decides most of this post: drive the capsule for a shorter time, or at a higher frequency, and the particles do not finish the trip and the contrast drops.

**A stop part way is a grey.** Switch the voltage off half way and the particles stay where they stopped, hanging in the fluid between the electrodes, and the pixel is grey. Only white and black end with the particles at the electrodes.

## Waveforms and the look-up table

A drive waveform is the sequence of voltages that takes a pixel to a grey level. A classic one has four stages: erase the old image, reset to black, clear to white, and write the new image. The middle two exist to wake the particles up, and give an accurate reference at the end of the third ([Wang and colleagues, Frontiers in Physics, 2021](https://www.frontiersin.org/journals/physics/articles/10.3389/fphy.2021.723106/full)). A Philips patent describes the same thing in other words: shaking pulses, a reset pulse that drives the pixel to a rail, then a driving pulse whose length sets the final grey ([US 7,623,113](https://patents.google.com/patent/US7623113B2/en)).

A controller does not work these out on the fly. It holds them as tables, and picks one per pixel by the transition, old colour to new colour. That is why my driver sends two planes: on the UC8179, in black-and-white mode, the old image goes to command `0x10` and the new one to `0x13`, and the pair of bits of each pixel selects one of four tables, white to white, black to white, white to black and black to black ([UC8179 datasheet](https://cursedhardware.github.io/epd-driver-ic/UC8179c.pdf), pages 17 and 19 to 22). There is also a table for the common electrode and one for the border.

A table is a short list of steps: a voltage level, a number of frames, and a repeat.

Here is a real one, the vendor's full-refresh table for a pixel that ends white, as my code carries it: `0x01, 0x54, 0x0A, 0x94, 0x00, 0x01`. On my board the top two bits of each phase byte are the level and the other six are the frame count, so `0x54` is 20 frames of drive one way, `0x0A` is 10 frames of none and `0x94` is 20 frames the other way. A pixel that ends black gets the same thing reversed. That layout is not the one the public datasheet describes; I worked it out from the board's timings, so it is inferred. The BUSY time grows by about 19.8 ms for every frame in a table, so wherever I need a frame time I quote 20 ms.

## How a grey is made

Grey is a position, not a colour. The Frontiers paper puts it plainly: a pixel shows different greys by adjusting the position of the particles. The 1998 paper's data shows the mechanism in one capsule: the longer you drive, the higher the contrast, until the particles have made a full trip and more time changes nothing. Stop earlier and the particles are only part of the way across, hanging in the fluid between the electrodes: that is a grey. In waveform terms, the length of the driving pulse sets the grey, and the reset before it brings the pixel to a known rail first. E Ink's list of waveform modes includes one with 16 greys and one with 4.

My four greys are exactly that. The driver plays 24 controller frames in all. A pixel that stays white gets no drive. The others drive toward black for a few frames and then hold: light grey for 1 frame, dark grey for 3, black for all 24. The four-grey refresh takes 634 ms in the demo. The ramp patches of the demo, read from a camera and normalised, come out at 1.000, 0.750, 0.344 and 0.000 for white, light, dark and black.

<div><a href="epaper-greys.svg"><img src="epaper-greys.svg" width="1100" height="690" loading="lazy" title="Animation: four greys from four drive lengths. Tap for full size." alt="Animation of four pixels, white, light grey, dark grey and black, each with a bar for its frames of drive out of 24: none, 1, 3 and 24. A short drive moves the black particles only part way up, so they hang in the fluid and the patch is grey; only 24 frames bring them to the top."></a></div>

In the cold the fluid thickens, so the same pulse moves the particles less far. My driver loads one set of tables for every temperature.

## Why the screen needs cleaning

A fast or partial refresh does not move every particle all the way: some stop in intermediate states, and after repeated partial refreshes the error accumulates and shows as ghosting, while a full refresh returns the particles to the two endpoints ([Waveshare e-paper tutorial](https://docs.waveshare.com/ESP32-Peripheral-Tutorials/Display/E-Paper)). There are two more reasons, both from the papers, the second from a [Philips patent application](https://patents.google.com/patent/US20070146561A1/en). A particle that has sat in one place for a long time moves less readily than the rest, and resetting to black and clearing to white wakes it up. And the charge that collects on the layers between the electrodes depends on the history of the voltages, so the grey you get depends on what was there before.

<div><a href="epaper-ghost.svg"><img src="epaper-ghost.svg" width="1100" height="700" loading="lazy" title="Animation: a short update leaves a ghost, a full clean removes it. Tap for full size." alt="Animation of one pixel under an old black mark next to a small page. A short update moves most particles to an end, but a few hang part way in the fluid and a faint grey shows. More short updates leave more of them hanging. A full clean puts every particle at an end and the grey is gone."></a></div>

There is a bookkeeping reason too. In a classic waveform the time at positive voltage must equal the time at negative voltage along each path, or charge builds up in the back plane and the display can be damaged. The vendor's full tables that my code carries are built that way. My own four-grey and fast tables are not: they drive toward black and then hold, and I do not know what that costs over the life of the panel.

This is also why a full refresh flashes. The stages that wake the particles, reset to black then clear to white, are the ones a viewer sees as the screen going black and white before the picture appears. Waveshare calls it full-screen flashing. In my code a full refresh is the vendor table above played over an all-white old plane: every pixel runs its long drive, hold and reverse sequence, about 50 frames and 1151 ms of BUSY time.

<div><a href="epaper-clean.svg"><img src="epaper-clean.svg" width="1100" height="840" loading="lazy" title="Animation: a full clean, slowed down. Tap for full size." alt="Animation of two pixels in a full clean, slowed down. Each is driven toward the other colour for 20 frames, held for 10 frames with no drive and driven back for 20 frames, with the drive chart under each capsule. Both flash and end where they started."></a></div>

The four-grey refresh needs the clean for one more reason. Its tables only drive toward black from white, so starting from whatever happens to be on the glass the entry would ghost the scene before it, and a second refresh over the picture would dose every grey pixel twice. So the grey path first runs a full refresh to white, which cost 1145 ms in the demo, and then the 634 ms grey refresh. When a clean comes back is a policy. My firmware runs the full body again after 4 partial updates; Waveshare gives 5 to 10, or once an hour, as a common practice and not a rule of the chip.

## How the refresh gets fast

The way to fast is to skip the stages that exist for cleaning. [E Ink's own manual for a 13.3-inch kit](https://shopkits.eink.com/en/download/0223011714bb676200/User%20Manual%20-%2013.3%27%27ePaper%20Display%20%28VB3300-NCB%29.pdf) shows it: it lists a waveform that does not flash and updates only the pixels that changed, driving each of them to black or white and nothing in between, for pen input and fast menu updates. E Ink's own FAQ says an update can take as little as 120 ms for the whole display, that because the ink holds its image only the regions that change need updating, and that current production modules do not support video rate updates.

The cost is the one the 1998 paper plotted. A shorter waveform cannot move every particle to an endpoint, so some are left behind, and that is ghosting. Frontiers makes the same point from the other side: in a classic waveform most of the time goes into the reset and clear stages, which is what faster designs shorten, and some give up the DC balance rule to do it.

My driver takes the same three steps. First, the common update has no reset stage and no whole-screen clear: a pixel is driven only when its bit changed, and one that stays white or black gets nothing. Second, the drive is short: 3 frames toward black, and 12 frames of clearing toward white for the pixels that a mark leaves. 3 frames of clearing left traces 12 to 16 grey levels under the page and 6 frames left 5 to 8, which is why the default is 12. Third, the controller keeps the old and the new plane in its own RAM, so a changed box can be rewritten through a partial window without a frame buffer in the microcontroller.

On the board a 3-frame step holds BUSY low for 103 ms and a 9-frame step for 222 ms, against 1151 ms for a full refresh: about eleven times faster on BUSY time for the step.

## How the TinyGo code does it

Now the code, in the order of that story. Everything below is in `x/devices/epd/uc8179` and the firmware in `drivers/panel`.

| Concept | Where it lives |
|---|---|
| Two planes, old and new | `Device` writes the old plane to `0x10` and the new to `0x13` |
| Tables from registers | `Panel: 0x3F`, five 42-byte tables sent on `0x20` to `0x24` |
| A full clean | the vendor tables, an all-white old plane, auto power-on and refresh |
| A fast step | `FastUpdater`: a short black drive and a 12-frame clearing drive |
| Only the changed box | `UpdateChanged` and the partial window |
| Four greys | `GreyTables` and `Boot.FourGrey`, after a full clean |

<div><a href="grey-planes.svg"><img src="grey-planes.svg" width="1100" height="470" loading="lazy" title="Diagram: a four-grey refresh, from the image to the controller. Tap for full size." alt="Diagram of a four-grey refresh. A grey image with two bits a pixel is sent as an old plane and a new plane. The controller reads the pair of bits of each pixel, picks one of four tables, and one full refresh plays them. One refresh takes 634 ms."></a></div>

## The panel and the wiring

The panel is 400 by 300, so a row is 50 bytes and one plane is 15,000 bytes. The controller sits on SPI: SCK on GPIO12, MOSI on 11, CS on 45, D/C on 46, RES on 47, BUSY on 48 (high means busy) and the panel's power on 7. The SPI clock is 4 MHz; the controller's datasheet allows 10 MHz, and `SetSPIHz` refuses anything above it.

## BUSY time, and the whole call

The times below are BUSY low: how long the panel's BUSY line stays low during a refresh, which the firmware prints as `low_ms`. The whole firmware call, from the command to the reply on the host's serial clock, takes longer: 2.31 s for the full refresh and 2.37 s for the 3-frame step. So I quote BUSY time throughout.

On the board a full refresh holds BUSY low for 1151 ms, a partial update for 558 ms, a window update of an 80 by 40 box for 559 ms, and a path step for 222 ms at 9 frames and 103 ms at 3. Treat them as what the board did for me, not as a specification. After four partial updates in a row the next call runs the full body, so a full refresh comes back by itself. The controller keeps the old and the new frame as two planes (command `0x10` and `0x13`), which is why an update call takes the old frame as well as the new one.

<div><a href="busy-times.svg"><img src="busy-times.svg" width="1100" height="430" loading="lazy" title="Diagram: BUSY low time by mode. The dashed bars are calculated. Tap for full size." alt="Bar chart of BUSY low time by refresh mode. Full refresh 1151 milliseconds, partial 558, window update 559, path steps 222 and 103. Two dashed bars, 83 and 63 milliseconds, are calculated."></a></div>

## Sending only the box that changed

`UpdateChanged` is the call for when one small thing moves. It compares the rows of the old and the new frame, finds the box of bytes that differ and sends only that box, with the controller's partial window set to it. A 40 by 24 mark costs 240 bytes on the bus instead of two whole planes. The controller still holds the planes of the last update, which would drive those pixels again, so the window also covers the box the last update changed. Frames that do not differ send nothing and return 0.

The first update after a power-up, after a failure, or after `Update` writes the whole glass, because the controller's RAM is then unknown. The window-only order follows the datasheet. The firmware's `window` pattern updates a box of 80 by 40 pixels, with 559 ms of BUSY low.

## Fast modes

A mode chooses how many controller frames the drive tables play. The default is 12 frames of clearing and 3 of black, and holds BUSY low for 297 ms. A whole step takes about half a second, and it is the mode my desk panel runs.

The three faster modes work out to about 102, 83 and 63 ms a refresh, from 43 ms fixed plus 19.8 ms a frame, which is 9.7, 12 and 16 updates a second. Fewer frames give a fainter drive, which means more ghosting.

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

This panel is the desk display of my AI agent team. [abugaga](https://github.com/itohio/abugaga) runs agents on my projects, and the panel shows what each of them is doing. Fast refresh is what lets it redraw as they work. How the agents get their work done is a post of its own.
