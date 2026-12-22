---
title: "How e-paper works, and how I drive it from TinyGo"
date: 2026-12-18T02:45:00+02:00
draft: false
slug: crowpanel-epaper-tinygo
description: "How e-paper particles, waveforms and greys work, why the screen needs cleaning, and how TinyGo drives a CrowPanel 4.2 inch with fast refresh and four greys."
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

A full refresh of my e-paper panel keeps the BUSY line low for about 1.15 seconds and, as I read the code, drives every pixel through black and white on the way to the picture. A short step update on the same panel keeps it low for about a tenth of a second, and the code's own comments say it can leave faint traces of whatever was there before. I wanted to know why those two behave so differently, and then I wanted to make the fast one fast enough to be useful, and the slow one give me four greys instead of two. This post is the journey: how an e-paper pixel works, what a waveform is, how a grey is made, why the screen needs cleaning, how a refresh gets fast, and then the TinyGo code that does it.

The panel is a CrowPanel 4.2 inch e-paper, 400 by 300 pixels, **black and white**, on an ESP32-S3-WROOM-1-N8R8 module, with a UC8179 controller. A word on names first. The code calls the grey mode "four-colour", but the panel has no colour: those are four grey levels, made from two bits a pixel, and I call them grey levels from here on.

The code is in [EasyRobot](https://github.com/itohio/EasyRobot), at the version I tested ([the tree](https://github.com/itohio/EasyRobot/tree/83bb5b27f17eaa4dcec161525473b37a3385a903)): the device is `x/devices/epd/uc8179` and the firmware is `drivers/panel`.

**What I have and have not seen.** Black and white full, partial and window refreshes ran on the board, once each, on 24 November. On 26 November I watched the four-grey demo on the panel, and it renders four grey levels. The demo ran the panel firmware's copy of the four-grey path, which is also in [one squashed commit on main](https://github.com/itohio/EasyRobot/tree/18a923ae). The `uc8179` code this post quotes is that path moved into the device package, with the same drive values, so the lines I quote below are the moved copy and not the code I saw flashed. My first four-grey runs ended with a 15 second BUSY timeout, because a table header byte was wrong; that is fixed. The fast modes have not been run on the glass. The animations below are drawings, not captures, and each one says so.

## How an e-paper pixel works

An E Ink film is millions of microcapsules, each about as wide as a human hair. Each holds white and black particles in a clear fluid, and the two kinds carry opposite charge ([E Ink, how it works](https://www.eink.com/tech/detail/How_it_works)). A field of one sign pulls one colour of particle to the top, where the viewer sees it, and the opposite sign pulls the other. I leave the signs out on purpose: the sources I read disagree on which pigment is positive. What matters is that the two kinds move in opposite directions.

Under the capsules sits a back electrode for every pixel, and over them a transparent front electrode. The first paper on this, Comiskey and colleagues in [Nature, 1998](https://www.nature.com/articles/28349), drew exactly that: a layer of capsules between a transparent top electrode and a bottom one. In their ink the capsules were 30 to 300 micrometres across, and printing the ink as a film of capsules is what solved the lifetime problem of earlier electrophoretic cells. Today E Ink also makes a version with microcups, open cups of fluid sealed on top, so I do not know which one my glass has. On my board the pixels are addressed by an active-matrix back plane and the controller's source and gate drivers; the glass is 400 by 300.

<div><a href="epaper-cell.svg"><img src="epaper-cell.svg" width="1100" height="600" loading="lazy" title="Animation: how one e-paper pixel changes. Tap for full size." alt="Animation of one e-paper microcapsule with black and white particles and a viewer on top. Voltage one way brings the white particles up, with no voltage the image stays, and voltage the other way brings the black ones up. An illustration, not a measurement."></a></div>

*Animation: one capsule, two voltages and no voltage. An illustration, not a measurement; sizes and speeds are not to scale. Tap for full size.*

Two things in that picture matter for everything that follows.

**The image stays with no power.** The 1998 paper saw an image stored for several months with no field at all, and called persistent display with zero power consumption the point of electronic paper. In their lab ink the charge on a particle was tiny, about 16 elementary charges, so with no field the pull of the capsule wall and of other particles wins over repulsion. That is their system's number, not today's ink's; what I take from it is that holding the picture needs no power.

**The particles are slow.** They move through a viscous fluid, so drag balances the electric force and they creep at a steady speed. The 1998 prototype's estimate was about 400 micrometres a second, which I quote only as the first ink's number. The same paper shows the trade that decides most of this post: drive the capsule for a shorter time, or at a higher frequency, and the particles do not finish the trip and the contrast drops.

## Waveforms and the look-up table

A drive waveform is the sequence of voltages that takes a pixel to a grey level. A classic one has four stages: erase the old image, reset to black, clear to white, and write the new image. The middle two exist to wake the particles up, and give an accurate reference at the end of the third ([Wang and colleagues, Frontiers in Physics, 2021](https://www.frontiersin.org/journals/physics/articles/10.3389/fphy.2021.723106/full)). A Philips patent describes the same thing in other words: shaking pulses, a reset pulse that drives the pixel to a rail, then a driving pulse whose length sets the final grey ([US 7,623,113](https://patents.google.com/patent/US7623113B2/en)).

A controller does not work these out on the fly. It holds them as tables, and picks one per pixel by the transition, old colour to new colour. That is why my driver sends two planes: on the UC8179, in black-and-white mode, the old image goes to command `0x10` and the new one to `0x13`, and the pair of bits of each pixel selects one of four tables, white to white, black to white, white to black and black to black ([UC8179 datasheet](https://cursedhardware.github.io/epd-driver-ic/UC8179c.pdf), pages 17 and 19 to 22). There is also a table for the common electrode and one for the border.

A table is a short list of steps: a voltage level, a number of frames, and a repeat. The datasheet's levels are GND, VDH, VDL and VDHR. They are not voltages in the table; the voltages themselves are set by other registers. I name no voltage for this panel, because my code does not and the record has none.

Here is a real one, the vendor's full-refresh table for a pixel that ends white, as my code carries it: `0x01, 0x54, 0x0A, 0x94, 0x00, 0x01`. On my board the top two bits of each phase byte are the level and the other six are the frame count, so `0x54` is VDH for 20 frames, `0x0A` is GND for 10 frames and `0x94` is VDL for 20 frames. A pixel that ends black gets the same thing reversed. One caution I owe you: that is not the layout the public datasheet describes. The datasheet puts four levels into one byte and four 8-bit counts into four more. Read that way, my fast step table would mean 134 frames of nothing, a refresh of about 2.7 seconds, and what the board did was 162 milliseconds and a mark that changed. With my layout the predictions at three points were 102, 162 and 1060 ms, against 103, 162 and 1151 measured. I worked the layout out from those timings; no one has read a table back from the chip, so it is inferred, not proven.

The same goes for the frame time. The datasheet's frame-rate table says the setting I send is 80 Hz, but the BUSY time grows by about 19.8 ms for every frame in a table, which is more like 50 Hz. I found nothing that explains the difference, so wherever I need a frame time I quote the 20 ms I measured.

## How a grey is made

Grey is a position, not a colour. The Frontiers paper puts it plainly: a pixel shows different greys by adjusting the position of the particles. The 1998 paper's data shows the mechanism in one capsule: the longer you drive, the higher the contrast, until the particles have made a full trip and more time changes nothing. Stop earlier and you get a grey. In waveform terms, the length of the driving pulse sets the grey, and the reset before it brings the pixel to a known rail first. E Ink's list of waveform modes includes one with 16 greys and one with 4.

My four greys are exactly that. The driver plays 24 controller frames in all. A pixel that stays white gets no drive. The others drive toward black for a few frames and then hold: light grey for 1 frame, dark grey for 3, black for all 24. The four-grey demo logged 634 ms for the refresh, and the ladder firmware, which plays a table of n frames, fits 163 + 19.8 n ms, 638 at n = 24. The ramp patches of the demo, read from a camera and normalised, came out at 1.000, 0.750, 0.344 and 0.000 for white, light, dark and black.

<div><a href="epaper-greys.svg"><img src="epaper-greys.svg" width="1100" height="716" loading="lazy" title="Animation: longer drive, a darker grey. Tap for full size." alt="Animation of four pixels, white, light grey, dark grey and black, each with a bar for its frames of drive out of 24: none, 1, 3 and 24. The more frames of drive, the more black particles reach the top and the darker the patch below. An illustration; the patch levels are measured."></a></div>

*Animation: four greys from four drive lengths. The dots are drawn, not counted; the grey levels under them are the ones I measured on the panel. Tap for full size.*

One thing I did not do is look at temperature. The fluid gets thicker when it is cold, so the same pulse moves the particles less far, and the Philips patent scales its reset and drive pulses with temperature to compensate. A controller like the UC8179 reads a temperature and keeps one set of tables per temperature range. Mine sends no temperature command and loads every table from registers, so one set serves every temperature. My greys were measured once, and the record does not name the temperature of the room.

## Why the screen needs cleaning

A fast or partial refresh does not move every particle all the way. Waveshare's tutorial says it directly: some particles stop in intermediate states, and after repeated partial refreshes the error accumulates and shows as ghosting; a full refresh drives the particles back and forth and returns them to the two endpoints ([Waveshare e-paper tutorial](https://docs.waveshare.com/ESP32-Peripheral-Tutorials/Display/E-Paper)). There are two more reasons, both from the papers, the second from a [Philips patent application](https://patents.google.com/patent/US20070146561A1/en). A particle that has sat in one place for a long time moves less readily than the rest, and resetting to black and clearing to white wakes it up. And the charge that collects on the layers between the electrodes depends on the history of the voltages, so the grey you get depends on what was there before.

<div><a href="epaper-ghost.svg"><img src="epaper-ghost.svg" width="1100" height="700" loading="lazy" title="Animation: a short update leaves a ghost. Tap for full size." alt="Animation of one pixel under an old black mark next to a small page. A short update moves most particles to an end but a few stop part way, and a faint grey shows where the mark was. More short updates let the strays pile up. A full clean removes the grey. An illustration, not a measurement."></a></div>

*Animation: a ghost, and its cleaning. An illustration, not a measurement: the dots are drawn, not counted. Tap for full size.*

There is a bookkeeping reason too. In a classic waveform the time at positive voltage must equal the time at negative voltage along each path, or charge builds up in the back plane and the display can be damaged. The same application warns that the leftover DC voltage, after many grey transitions, can cause severe image retention and shorten the life of the display. The vendor's full tables that my code carries are built that way: 20 frames one way, 10 of nothing, 20 frames the other, which the code's own comment calls charge-balanced. My own four-grey and fast tables are not. They drive toward black and then hold, and I do not know what that costs over the life of the panel.

This is also why a full refresh flashes. The stages that wake the particles, reset to black then clear to white, are the ones a viewer sees as the screen going black and white before the picture appears. Waveshare calls it full-screen flashing. In my code a full refresh is the vendor table above played over an all-white old plane: every pixel runs its long drive, hold and reverse sequence, about 50 frames by my reading and 1151 ms of BUSY time in the one run I recorded.

<div><a href="epaper-clean.svg"><img src="epaper-clean.svg" width="1100" height="840" loading="lazy" title="Animation: a full clean drives every pixel through black and white. Tap for full size." alt="Animation of two pixels in a full clean, slowed down. Each is driven toward the other colour for 20 frames, held for 10 frames with no drive and driven back for 20 frames, with the drive chart under each capsule. Both flash and end where they started. An illustration, not a measurement."></a></div>

*Animation: a full clean, slowed down. An illustration; the real clean is about 1.15 seconds on this panel, measured once. The chart is the vendor table my code carries. Tap for full size.*

The four-grey refresh needs the clean for one more reason. Its tables only drive toward black from white, so starting from whatever happens to be on the glass the entry would ghost the scene before it, and a second refresh over the picture would dose every grey pixel twice. So the grey path first runs a full refresh to white, which cost 1145 ms in the demo, and then the 634 ms grey refresh. When a clean comes back is a policy. My firmware runs the full body again after 4 partial updates; Waveshare gives 5 to 10, or once an hour, as a common practice and not a rule of the chip.

## How the refresh gets fast

The way to fast is to skip the stages that exist for cleaning. E Ink's own waveform modes show it: a mode called DU is very fast and non-flashing, but only for pixels going to black or white; A2 is fast and non-flashing for page turning and simple animation, at reduced contrast, and the vendor recommends a white image before and after a run of them. E Ink's own FAQ says an update can take as little as 120 ms for the whole display, that because the ink holds its image only the regions that change need updating, and that current production modules do not support video rate updates.

The cost is the one the 1998 paper plotted. A shorter waveform cannot move every particle to an endpoint, so some are left behind, and that is ghosting. Frontiers makes the same point from the other side: in a classic waveform most of the time goes into the reset and clear stages, which is what faster designs shorten, and some give up the DC balance rule to do it.

My driver takes the same three steps. First, the common update has no reset stage and no whole-screen clear: a pixel is driven only when its bit changed, and one that stays white or black gets nothing. Second, the drive is short: 3 frames toward black, and 12 frames of clearing toward white for the pixels that a mark leaves. The comments in my code say that 3 frames of clearing left traces 12 to 16 grey levels under the page and 6 frames left 5 to 8, which is why the default is 12; I quote that as the comment, not a measurement I made again. Third, the controller keeps the old and the new plane in its own RAM, so a changed box can be rewritten through a partial window without a frame buffer in the microcontroller.

What I have measured, once each: a 3-frame step holds BUSY low for 103 ms, a 9-frame step for 222 ms, a full refresh for 1151 ms. That is about eleven times faster on BUSY time for the step. What I have not measured is the ghosting of the fast modes, and any real frame rate. The numbers for the faster modes are a model.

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

<div><a href="grey-planes.svg"><img src="grey-planes.svg" width="1100" height="470" loading="lazy" title="Diagram: two bit planes, four tables, one refresh. Tap for full size." alt="Diagram of a four-grey refresh, drawn from the code. A grey image with two bits a pixel is sent as an old plane and a new plane. The controller reads the pair of bits of each pixel, picks one of four tables, and one full refresh plays them. The demo of 26 November ran this path and showed four grey levels on the glass."></a></div>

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

A mode chooses how many controller frames the drive tables play. This is `x/devices/epd/uc8179/mode.go`, lines 15 and 18 to 26, with its own comments. The first comment is left out, because it names an old commit; it says the default is 12 frames of clearing and 3 of black, 297 ms measured.

```go
const (
	// …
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

Four grey levels render on the panel. I saw it in the demo of 26 November, whose picture scene, the Earthrise, shows four levels. The demo logged `grey_ms=634` for the four-grey refresh and `clear_ms=1145` for the white clear before it, on every picture and every ramp refresh: ten log lines, all alike, with no error. A separate ladder firmware, which plays a table of n frames, logged a BUSY low time of 163 + 19.8 n ms, which is 638 ms at n = 24, the default. Both are from 26 November, in separate flashes, so treat them as what the board did on that day.

The runs that ended `err busy low_ms=15000` were early ladder tests. Their table header byte was wrong: the controller read the byte as a group of about 100 frames, 1.26 s per count, so a table of 12 frames outran the 15 s BUSY limit. With the header byte `0x01`, which the code's comment documents, the ladder ran and put grey on the glass.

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

- Whether the moved copy of the four-grey code in `uc8179` has run on the glass. I did not flash it for this post; the demo I saw ran the panel firmware's copy.
- Ghosting at any mode.
- What frame rate the panel can show. One window update took about half a second of BUSY time, measured once.
- The window-only update order on the glass.

The code is in [EasyRobot](https://github.com/itohio/EasyRobot).
