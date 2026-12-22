---
title: "tinygui demos: a small screen in a few lines of TinyGo"
date: 2026-12-18T01:15:00+02:00
draft: false
slug: tinygui-small-screen-demos
description: "A hello screen in 20 lines of tinygui, a fire effect on an LED-matrix grid and a real waterer app: what a small TinyGo UI costs in lines, flash and allocations."
thumbnail: "hello.png"
codeMaxLines: 30
author: admin
categories:
 - Technology
 - Hardware
tags:
 - TinyGo
 - tinygui
 - Display
 - UI
 - M5StickC
 - Embedded
series:
 - tinygui
---

A screen with a button on it, and a counter that goes up when you press, fits in one short Go file. What I wanted to know is what that costs on a chip. **TinyGo is Go for tiny spaces. tinygui is UI for tiny spaces.** So here are three programs built on [tinygui](https://github.com/itohio/tinygui), my UI library: a hello screen, a fire effect and a real app, and for each one the lines, the flash and the allocations. The code is tinygui at its tag [v0.3.0](https://github.com/itohio/tinygui/tree/v0.3.0).

<div>
<a href="stack.svg"><img src="stack.svg" width="1100" height="560" loading="lazy" title="Diagram: the tinygui stack, display to main. Tap for full size." alt="Diagram of the tinygui stack from the bottom: the display, fb framebuffers, draw helpers, the ui root package, widget and layout and container, and the main and screen function of the application itself; beside it, the path of one button press from the board button to press, the button callback and the next draw of the value label"></a>
</div>

## The smallest screen: hellobutton

The smallest screen with a control is in `examples/hellobutton`: a title, a button that counts its presses, and the count. This is the whole file ([main.go at v0.3.0](https://github.com/itohio/tinygui/blob/v0.3.0/examples/hellobutton/main.go)):

```go
// Command hellobutton is the smallest tinygui screen with a control: a title,
// a button that counts its presses, and the count. This file is the whole UI;
// host.go draws it to a PNG and board_m5stick.go runs it on an M5StickC.
package main

import (
	ui "github.com/itohio/tinygui"
	"github.com/itohio/tinygui/container"
	"github.com/itohio/tinygui/fb"
	"github.com/itohio/tinygui/layout"
	"github.com/itohio/tinygui/widget"
)

// screen builds the UI in a w by h box and returns it with the function a
// board calls when its button is pressed. Everything is allocated here.
func screen(w, h uint16) (root ui.Widget, press func() bool) {
	presses := int32(0)
	title := widget.NewFitLabel(ui.DefaultFont, func() string { return "Hello, tinygui" }, fb.Lit)
	button := widget.NewFitButton(nil, "Press me", func() { presses++ })
	count := widget.NewFitValueLabel(nil, widget.Format{Prefix: "Pressed: "}, func() int32 { return presses })
	button.SetSelected(true) // drawn as the cursor is on it
	root = container.New[ui.Widget](w, h,
		container.WithPadding[ui.Widget](4, 2),
		container.WithLayout[ui.Widget](layout.VList(3)),
		container.WithChildren[ui.Widget](title, button, count))
	return root, button.Activate
}
```

![The hello screen drawn by the example, enlarged three times: the title Hello, tinygui in white on black, the button Press me as a white bar with black text, and under it the line Pressed: 1](hello.png "The screen after one press, as the example draws it to a PNG (384 × 192).")

That is 20 lines of code, counting the non-blank, non-comment lines of the file, with the imports. It is the UI and not a whole program: the display and the input are in two more files, `host.go` (47 lines, draws the screen to a PNG on a computer) and `board_m5stick.go` (35 lines, runs it on an M5StickC). A whole program is the three of them.

The screen is built once, in `screen`, and nothing is allocated after that. Drawing a frame allocates nothing, and a test checks it (`TestScreenDrawAllocatesNothing`, using tinygui's `uitest.ZeroAllocDraw`). The board path does allocate while the board is set up, in the display configuration and the driver.

**Run it on a computer.** This works with no board and no checkout, and writes a 384 × 192 PNG of 1,983 bytes, the same file, byte for byte, as the picture in the repository:

```sh
go run \
  github.com/itohio/tinygui/examples/hellobutton@v0.3.0 \
  -out hello.png
```

**Build it for the M5StickC** (an 80 × 160 LCD; the big button presses):

```sh
git clone \
https://github.com/itohio/tinygui
cd tinygui
git checkout v0.3.0
tinygo build \
  -target=m5stick-c \
  -tags=m5stickc \
  -size short \
  ./examples/hellobutton
```

TinyGo reported `code 86540, data 3028, bss 4712`, which is 89,568 bytes of flash and 7,740 bytes of RAM. I have built this for the M5StickC and I have not flashed it, so the claim here is that it builds.

## Fire on a grid of dots

The second example is the classic Doom fire, in `examples/fire`: 95 lines of code that draw a 64 × 48 grid of round dots, like an LED matrix, with tinygui's `CellGrid` widget, 5 pixels to a dot, so the picture is 320 × 240. The palette has 37 colours. The heat spreads up from a burning bottom row, and each cell takes the heat of the cell below it, drifted sideways by one at most and cooled by 0 to 2 ([fire/main.go, lines 47-66](https://github.com/itohio/tinygui/blob/v0.3.0/examples/fire/main.go#L47-L66)):

```go
// step spreads heat up from the burning bottom row: each cell takes the
// heat of the cell below, drifted sideways and cooled by 0-2 at random
// (on average 1 per row: flames about 36 of the 48 rows tall).
func step(rng *rand.Rand, cells []uint8) {
	for x := range w {
		cells[(h-1)*w+x] = hot
	}
	for y := 1; y < h; y++ {
		for x := range w {
			v := cells[y*w+x]
			nx := min(max(x+rng.IntN(3)-1, 0), w-1)
			if cool := uint8(rng.IntN(3)); v > cool {
				v -= cool
			} else {
				v = 0
			}
			cells[(y-1)*w+nx] = v
		}
	}
}
```

![An animated picture of fire made of round dots: white at the bottom edge, then yellow, orange and red dots thinning out to dark flecks towards the top](fire.gif "The fire example's output: the GIF from the repository's README.")

It needs no board either:

```sh
go run \
  github.com/itohio/tinygui/examples/fire@v0.3.0 \
  -out fire.gif
```

That writes 60 frames, 320 × 240, in a few seconds, the build and the downloads included. With the default seed every run draws the same fire, and it is the GIF above, the one in the README, byte for byte; `-seed N` draws another. The same grid widget drives the badge demos in [tinytufty2040](https://github.com/itohio/tinytufty2040).

## A real app: the waterer

The third demo is a real app: my waterer, [tinywater](https://github.com/itohio/tinywater), ported to tinygui ([the port](https://github.com/itohio/tinywater/tree/756a3e14293abd14d28f055a977d5c22bb35c581)). It does not require v0.3.0, only an earlier pushed tinygui version, with no `replace` directive in `go.mod`.

It was a real device, and I built it. It had four peristaltic pumps and four capacitive soil-moisture sensors, all run from one Pico. A USB-C port alone could not supply enough current for all four pumps, so the waterer ran from 12 V: a small USB-C power-delivery sink board, which AliExpress sells as a "decoy", asked the charger for 12 V, and a 5 V DC-DC buck converter fed the Pico from it. It is not in use any more.

<div>
<a href="waterer.svg"><img src="waterer.svg" width="640" height="640" loading="lazy" title="Diagram: how the waterer is powered and wired. Tap for full size." alt="Diagram of the waterer: a 12 volt USB-C sink board feeds a pump switching stage, which drives four peristaltic pumps, and a 5 volt DC-DC buck converter, which powers the Pico. The Pico outputs GP10 to GP13 control the pump switching, and four capacitive soil sensors feed the Pico analog inputs ADC0 to ADC3"></a>
</div>

<!-- photo slot 1: his photo of the waterer: the box, the pumps, the sensors in the soil -->

What the code shows is the Pico's side. Each pump was one output pin, GP10 to GP13 (`pins_pico.go` lines 17 to 20), set high to run it and low to stop it; the stage between the pin and the pump was part of my build and the code does not name it. Each sensor was one analog input, ADC0 to ADC3 (`main.go` line 58). Every 100 ms the loop reads each sensor and mixes it into a smoothed level, a tenth new reading and nine tenths old (`internal/app/waterer.go` lines 37 to 40, `main.go` lines 87 and 109). While watering is switched on, a pump starts when its level goes above the high threshold and stops only when the level falls below the low one, so it does not flicker on and off around a single value (`waterer.go` lines 53 to 57). At night every pump is off, and night is everything after the first nine hours of each twenty-four since power-up (`waterer.go` lines 66 to 70).

![One of the six screens of the waterer app, drawn by its own screen code: four horizontal bars, each with tick marks for low and high levels, and under them a status line of three numbers in brackets, 0.520, 0.700 and 0.650](waterer-screen.png "One of the waterer's six screens, drawn on a computer by the app's own code.")

The honest result is in lines. I count the non-blank, non-comment lines of its two UI files, `internal/app/ui.go` and `internal/app/buttons.go`. They went from 179 after the first pass of the port to 156 after the second and 142 after the third, which is 37 lines fewer, 21 percent. There is also a wider count, which measures something else. Before the port the UI was 188 lines across `ui.go`, part of `waterer.go`, `main.go` and some constants, and after the first pass it was about 190: the port made the UI no shorter, and two more small tinygui pieces, a row of fit labels and `ui.Shift`, were needed to get to 142.

<div>
<a href="lines.svg"><img src="lines.svg" width="1100" height="420" loading="lazy" title="Diagram: the waterer's UI code, in lines. Tap for full size." alt="Diagram of two groups of bars: the wider count of the UI code of the waterer, 188 lines before the port and about 190 after the first pass, and the count of two files, 179 lines after the first pass, 156 after the second and 142 after the third, with the flash change as a note underneath"></a>
</div>

The firmware did not get smaller. Built for the Pico, flash went from 389,504 bytes before the port to 397,500 after it, which is 7,996 bytes more, 2.1 percent, and RAM from 6,596 to 6,732 bytes. So the screen code is 21 percent shorter and the firmware 2 percent bigger. The increase came in three steps: 1,044 bytes in the first pass, 6,008 in the second, all of it the waterer's own change (updating tinygui cost 0 bytes there), and 944 in the third, 304 of them from updating tinygui.

What did not change is what you see. After the first pass the six screens are byte-identical to the six drawn before the port. The second pass moved the bar's threshold marks by at most 1 pixel, and after the third the six screens equal the second pass's. The app's 24 tests pass on the computer, and when I list its allocations with `tinygo build -print-allocs=tinywater`, they are all constructors: nothing allocates while the app runs, and a test that draws a frame and counts allocations passes. I built this version for the Pico and have not flashed it to the device.

## What the abstractions cost

tinygui keeps a harness, `internal/overhead`, that pairs each abstraction with a hand-written version that draws the same bytes with the same allocations, none, and measures the difference. At v0.3.0 there are 17 pairs, and a release check fails when one of them costs more than 32 bytes over its recorded baseline, allocates, or disappears. It passed: `ohcheck: ok, 17 pairs within 32 B of the baseline main, no allocations`.

These are the flash costs of 12 of the 17 pairs on an RP2040, the abstraction's program minus the hand-written one, with the empty program's 16,712 bytes taken off both:

Each row is one pair: the abstraction's program against the hand-written one.

| Pair | Flash |
|---|---|
| `fill` | +64 B |
| `label` | −144 B |
| `hold` | +80 B |
| `knob` | +336 B |
| `bar` | +480 B |
| `button` | +880 B |
| `theme` | +976 B |
| `row` | +1,776 B |
| `shift` | +2,272 B |
| `fit` | +2,384 B |
| `page` | +2,400 B |
| `banded` | +44,064 B |

What the pairs compare, where I can say it plainly:

- `fill`: an interface call on `fb.Canvas` against a concrete `*fb.Mono`;
- `label`: `ValueLabel` against hand-placed `strconv`;
- `hold`: `gesture.HoldTiers`;
- `bar`: `ThresholdBar`;
- `theme`: colours from `ui.Theme.Colors` against constants;
- `shift`: `ui.Shift`;
- `fit`: a container with a fit label and buttons;
- `page`: `valuepage`;
- `banded`: `fb.PaintPages`, which links `fmt`.

Of these 12, the label is the only one smaller than the hand-written version. RAM is the same with and without the abstraction in every pair but `banded`, which is 1,336 bytes against none. The pairs also have times, from the host's benchmark on a laptop; they move with the machine and I did not run them on the chip, so I do not quote any.

## How it compares

Next to LVGL and Fyne, tinygui covers 34 of the 38 features on my own list of widgets, layouts, navigation, input and theming. That list is mine and not everything those libraries have, and it is a table of what is present, not of quality or speed. The four it does not have yet are text entry, a spinner, page-transition animation and touch input.

## Try it

The two examples run with the commands above. The waterer needs its Pico to run: I have built it for the Pico but not flashed it. To build it:

```sh
git clone \
https://github.com/itohio/tinywater
cd tinywater
git checkout \
756a3e14293abd14d28f055a977d5c22bb35c581
tinygo build \
  -target=pico \
  -size short .
```

TinyGo reports 397,500 bytes of flash and 6,732 bytes of RAM, the figures above.

If you only want to see the idea, run the hello example from the clone of tinygui in the M5StickC step, change the `title` string in line 18 of `examples/hellobutton/main.go`, and run `go run ./examples/hellobutton -out hello.png` again.
