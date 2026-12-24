---
title: "A Tufty 2040 badge UI in TinyGo with tinygui"
date: 2026-12-22T21:48:00+02:00
draft: false
slug: tinygui-tufty-badge
description: "A Pimoroni Tufty 2040 badge running a 320x240 UI in TinyGo with tinygui: up to 16 pages, live demos and a light scope, drawn in eight bands."
thumbnail: "thumbnail.png"
codeMaxLines: 35
author: admin
categories:
 - Technology
 - Hardware
tags:
 - TinyGo
 - tinygui
 - RP2040
 - Tufty 2040
 - Display
 - UI
series:
 - tinygui
---

**TinyGo is Go for tiny spaces. tinygui is UI for tiny spaces.** This is the first of a few posts about tinygui, my UI library for small screens, and it starts on a Pimoroni Tufty 2040 badge: an RP2040 with 264 KB of RAM and a 320×240 colour screen.

The badge program is [tinytufty2040](https://github.com/itohio/tinytufty2040). It is a home page of live demos plus a showcase of tinygui's widgets, layouts and overlays, and every page is built when the badge starts, so nothing is allocated afterwards. The code below is from [the repository](https://github.com/itohio/tinytufty2040/tree/7f5008d1bbf52d31439cde2bd6db89a68df5fb25), and each snippet links to its place in it.

<div>
<a href="stack.svg"><img src="stack.svg" width="1100" height="600" loading="lazy" title="Diagram: the badge firmware, input and output. Tap for full size." alt="Diagram of the badge firmware: five buttons and the USB serial console come in through button.poll and App.Press to a ui.Navigator on each page; the pages draw into a 30-row RGB565 framebuffer band, which board/lcd.go pushes to the ST7789 with PIO and DMA"></a>
</div>

## What is on the badge

The tab bar runs along the top, and these are its pages, in order: **Demos, Dash, Gauge, Ctrl, Image, Flow, List, Log, Life, Water, Fire, Pong, Boids, Scope**. That is 14 pages. If an MPU6050 motion sensor is wired to the badge's debug pads, a **Calib** page goes first and a **Motion** page goes before Scope, which makes 16.

- **Demos** is the home page: a tile for each demo, which opens full screen.
- **Dash, Gauge, Ctrl, Image, Flow, List** and **Log** are the tinygui showcase: widgets, layouts and overlays. The Log page writes a line for every button press, such as `press a` or `press up long`.
- **Life, Water, Fire, Pong** and **Boids** are the demos. Life is Game of Life on the screen's full 320×240, with newborn cells bright and the just-died dim, Water is the particle liquid from my [EasyRobot](https://github.com/itohio/EasyRobot) library, and Boids is a flock in a box that the badge's tilt or the buttons turn and shake.
- **Scope** is an oscilloscope for the badge's light sensor: the readings are captured into a ring by DMA, with a trigger, time bases and a full-screen view, and a flat-topped, saturated trace is marked as clipped.

![Animated picture of the Demos home page on the badge: a grid of tiles for Life, Water, Fire, Pong and Boids, with dots, bars and a flock moving inside them and a speed control below](badge-demos.gif "The Demos home page on my badge: a tile for each demo, Life, Water, Fire, Pong and Boids, all moving.")

![Animated picture of the Dash page on the badge: a running clock, the battery voltage, a line of light sensor history, a battery bar and a light bar, and bars for button presses](badge-dash.gif "The Dash page: a running clock, the battery voltage, the light sensor with its history as a line, and the button presses as bars.")

![Animated picture of the badge showing seven pages in turn, each for about a second: Scope, Gauge, Ctrl, Image, Flow, List and Log](badge-tour.gif "A quick tour on my badge: Scope, Gauge, Ctrl, Image, Flow, List and Log.")

![Animated picture of the Pong page on the badge with its settings, then Pong full screen with two paddles, the score and the ball in play](badge-pong.gif "The Pong page, and then Pong full screen: two paddles, the score and the ball in play.")

![Animated picture of the Fire demo full screen on a badge held at an angle: orange and yellow flames that lean and flow as the badge tilts](badge-fire.gif "Fire, full screen. The flames lean and flow as I tilt the badge.")

When the badge powers up, a gopher animation plays, with a progress bar and the name of the stage being built below it, and then the app opens on Boids. A button press or a serial command skips the gopher. The Controls page has an Auto BL row: the light sensor sets the backlight, and never below 30 percent.

![Animated picture of my Tufty 2040 badge on a cutting mat: the screen is dark, then shows a gopher and the word TinyGo, then the Boids page with its tab bar, a settings list and a footer line with the build name and 14fps](badge-boot.gif "Power-up on my badge: the gopher, then the Boids page.")

## How it is put together

The program has two halves. The `app` package is the whole UI and the demos, and it has no board code in it, so it runs in a simulator on a computer as well as on the badge. The board files hold what only the badge has: the screen driver, the buttons, the motion sensor and the serial console.

tinygui is the middle. In `app` and the board files, the root `tinygui` package (`ui`) is imported by 22 files, `widget` by 13, `layout` by 11, `container` by 5, `animation` by 2, `fb` by 1 and `draw` by 1. The chip-specific code is not tinygui's, and I kept it that way: the board driver, the button polling and the console are in the badge's repository.

Getting the screen onto the badge needs one piece of tinygui first, and that is the next section.

## Eight bands instead of a frame buffer

A full 320×240 frame in 16-bit colour is 153,600 bytes, which is more than half of the RP2040's RAM. So the frame is drawn in bands, into one buffer the size of a band. I started with three bands of 80 rows, a 51,200-byte buffer, and with the motion sensor's pages in, setup ran out of memory at boot. The bands are now 30 rows, eight of them, in a 19,200-byte buffer. Each band costs a walk of the widget tree, about 2.3 ms a frame, so fewer, taller bands are faster, and shorter ones leave the heap more room.

The widgets draw into the band at memory speed, and each band is pushed to the panel in one go, so there is no clear-then-draw flicker. This is the whole setup ([main_tufty2040.go, lines 31-33 and 55-62](https://github.com/itohio/tinytufty2040/blob/7f5008d1bbf52d31439cde2bd6db89a68df5fb25/main_tufty2040.go#L31-L62)):

```go
const bandRows = app.BandRows

var pixels [app.ScreenW * bandRows]uint16

// …

fb := framebuffer.NewRGB565Band(app.ScreenW, app.ScreenH, bandRows, pixels[:], func(f *framebuffer.RGB565) error {
	rows := f.Pix[:int(min(f.H, f.ScreenH-f.Y0))*int(f.W)]
	panel.Push(f.Y0, rows)
	// … (a serial dump of the rows, when one is asked for)
	return nil
})
```

`NewRGB565Band` is tinygui's `fb` package. It gets the buffer and a flush function, and the flush function is the only place where the badge's screen driver comes in.

The driver itself ([board/lcd.go](https://github.com/itohio/tinytufty2040/blob/7f5008d1bbf52d31439cde2bd6db89a68df5fb25/board/lcd.go)) talks to the ST7789 over an 8-bit parallel bus on GPIO14 to GPIO21, with the write strobe on GPIO12. Commands are bit-banged. The pixels go through state machine 0 of the RP2040's PIO0 block, fed by a DMA channel that the badge claims from EasyRobot's [`x/devices/dma`](https://github.com/itohio/EasyRobot/tree/34deb953679e8abad26e227c24b0064c3bda9e76/x/devices/dma), at 80 ns a byte. No file of the badge names a DMA register. The panel is mounted upside down on the badge, so the driver rotates it by 180 degrees.

## One frame

The main loop polls the buttons on every pass. Every 33 ms it runs a frame: the app updates, and then for each of the eight bands it draws into the buffer and pushes the band ([main_tufty2040.go, lines 224-272, with cuts](https://github.com/itohio/tinytufty2040/blob/7f5008d1bbf52d31439cde2bd6db89a68df5fb25/main_tufty2040.go#L224-L272)):

```go
if now.Sub(last) >= frameTime {
	last = now
	// …
	a.Update(now)
	// …
	for i := range fb.Bands() {
		fb.SetY0(int16(i * bandRows))
		// …
		a.Draw()
		// …
		_ = fb.Display()
		// …
	}
	// …
	if first { // light the panel only after the first full frame
		first = false
		hw.SetBacklight(a.Backlight())
		// …
	}
}
```

The 33 ms is `frameTime`, so it is a target of about 30 frames a second. On my badge, with the motion sensor on, the stats line reads between 8 and 16 frames a second: 16 on Pong, 8 on Water. The backlight stays off until the first full frame has been pushed, and then the app sets it.

![Animated picture of the Boids page on the badge: a few dots flock across the dark area beside the settings list, and the footer shows the button hints and 13fps](badge-boids.gif "The Boids page running, with the frame rate in the footer: 13 fps.")

![Animated picture of the Boids page while a hand tilts the badge to one side and back: the white dots of the flock move across the screen as the badge moves](badge-tilt.gif "Boids reacting, as I tilt the badge in my hand. The footer reads 12 fps.")

<div>
<a href="frame.svg"><img src="frame.svg" width="1100" height="360" loading="lazy" title="Diagram: one frame of the badge. Tap for full size." alt="Diagram of one frame as a timeline: Update, then eight times a Draw into the band buffer followed by a Push of that band, then the buttons are polled until the next frame is due"></a>
</div>

## Buttons

The badge has five buttons. The board code polls their pins, and turns pin levels into presses for the app: a press that is held for 500 ms or longer is a long press, and the UP and DOWN buttons repeat every 120 ms while held ([badge_tufty2040.go, lines 175-219](https://github.com/itohio/tinytufty2040/blob/7f5008d1bbf52d31439cde2bd6db89a68df5fb25/badge_tufty2040.go#L175-L219)):

```go
const (
	holdTime   = 500 * time.Millisecond
	repeatTime = 120 * time.Millisecond
)

// latchTaps turns the interrupt latch on (`latch 0` for the before/after test).
var latchTaps = true

func newButton(pin machine.Pin, id app.Button, repeat bool) *button {
	pin.Configure(machine.PinConfig{Mode: machine.PinInputPulldown}) // active high
	b := &button{pin: pin, id: id, repeat: repeat}
	pin.SetInterrupt(machine.PinRising, func(machine.Pin) {
		volatile.StoreUint32(&b.edges, volatile.LoadUint32(&b.edges)+1)
	})
	return b
}

func (b *button) poll(a *app.App, now time.Time) {
	pressed := b.pin.Get()
	edges := volatile.LoadUint32(&b.edges)
	tapped := edges != b.seen && latchTaps
	b.seen = edges
	switch {
	case pressed && !b.down:
		b.down, b.since, b.rep = true, now, now
		if b.repeat {
			a.Hold(b.id, true)
			b.press(a, false)
		}
	case pressed && b.down && b.repeat:
		if now.Sub(b.since) >= holdTime && now.Sub(b.rep) >= repeatTime {
			b.rep = now
			b.press(a, true)
		}
	case !pressed && b.down:
		b.down = false
		if b.repeat {
			a.Hold(b.id, false)
		} else {
			b.press(a, now.Sub(b.since) >= holdTime)
		}
	case !pressed && tapped: // pressed and released between two polls
		b.press(a, false)
	}
}
```

A rising-edge interrupt on each pin counts presses, so a tap that starts and ends between two polls, shorter than a frame, still counts as a press. `App.Press(id, long)` is all the app knows about the hardware. The USB serial console feeds the same `Press`, which is why a press from the keyboard and a press on the badge write the same line on the Log page.

## Pages as data

Each page is a tinygui widget tree with its own `ui.Navigator` for focus and activation, and the list of pages is plain data. The tab bar and the Demos tiles come from it ([app/app.go, lines 316-322 and 351](https://github.com/itohio/tinytufty2040/blob/7f5008d1bbf52d31439cde2bd6db89a68df5fb25/app/app.go#L316-L351)):

```go
	defs := []pageDef{
		{"Demos", a.pageDemos, a.menu},
		{"Dash", a.pageDashboard, nil}, {"Gauge", a.pageGauges, nil}, {"Ctrl", a.pageControls, nil},
		{"Image", a.pagePictures, nil}, {"Flow", a.pageLayouts, nil}, {"List", a.pageList, nil}, {"Log", a.pageLog, nil},
		{"Life", a.pageLife, a.life}, {"Water", a.pageWater, a.water}, {"Fire", a.pageFire, a.fire},
		{"Pong", a.pagePong, a.pong}, {"Boids", a.pageBoids, a.boids},
	}
	// …
	a.pages = container.NewPages(ScreenW, bodyH, specs, container.WithHistory(pagesHistory)) // default: every page kept
```

`container.NewPages` holds the pages, and at the end of setup `BuildAll` builds every one of them, so no page is built, and nothing allocated, while the badge is running. The Calib, Motion and Scope pages are appended to this list when the sensor or the light sampler is there.

## No allocation after setup

That last claim is a test, not a promise. `TestDemoAllocatesOnlyInSetup` builds the real firmware with `tinygo build -target=tufty2040 -print-allocs=github.com/itohio/tinytufty2040 .` and fails if the compiler reports a heap allocation outside setup.

Three more tests count `malloc` calls per frame: `TestPagesDrawFramesWithoutAllocating`, `TestMenuRoundAllocatesNothing` and `TestEffectsRunWithoutAllocating`. They run on the computer, not on the badge; only the build and the allocation check above use TinyGo. A last test, `TestSetupFitsTheChipHeap`, models the chip's heap and fails if building the whole UI leaves less than 24,000 bytes of it free. On the chip, the console's `mem` command reads 23 KB free after boot, on every page.

## Pictures that cannot drift

The firmware has a test, `TestFramesKeepTheirPixels`, that draws 91 frames, eight 30-row bands each, from the Calibration and Motion pages, and compares an FNV-64a hash of each frame, all its bands together, against `app/testdata/frames.txt`. A change that moves a pixel or a colour on those pages fails it.

## Size, and build it yourself

To build it:

```sh
ORG=https://github.com/itohio
git clone $ORG/tinytufty2040
cd tinytufty2040
git checkout \
7f5008d1bbf52d31439cde2bd6db89a68df5fb25
GOWORK=off GOFLAGS=-mod=readonly \
  tinygo build -target=tufty2040 \
  -stack-size=6KB -size short \
  -o tufty.uf2 .
```

That image is 406,484 bytes of flash, about 397 KiB, and 35,212 bytes of static RAM, about 34 KiB, of the 264 KB the README gives for the chip. It needs no sibling checkouts of tinygui or EasyRobot: `go.mod` points at the published tinygui and at an EasyRobot version, with no `replace` line.

To get it onto the badge, the usual RP2040 way works: hold BOOTSEL, plug it in, and copy the `.uf2` to the drive that appears.

If you have no badge, the same checkout runs the UI on a computer. This writes PNG frames of a scripted tour of the pages into `shots/`, each 320 × 240:

```sh
GOWORK=off GOFLAGS=-mod=readonly \
  go run ./sim -out shots
```


## What tinygui did, and where it stops

On the badge, tinygui is the whole interface. The firmware and the simulator hold no copy of its UI code: they use `draw.ScaledFont`, `ui.FillRect`, `ui.DurationAdd` and `ui.DurationSub`.

Everything that touches the chip I kept in the badge's own repository: the screen driver, the buttons and the serial console. tinygui draws the pages and moves the focus, and the badge decides how the pixels reach the glass. Keeping the chip out of the interface code is also why the same pages run in the simulator on a computer.

## What is next

More tinygui posts will follow in this series. The first is [tinygui demos: a small screen in a few lines of TinyGo](/blog/tinygui-small-screen-demos/). If you want the TinyGo side of the audio and DSP work I do on the same chip, the [lofi noise pedal](/blog/lofi-noise-pedal/) post covers PIO, DMA and two cores on an RP2040. The libraries are on GitHub: [tinygui](https://github.com/itohio/tinygui) and [EasyRobot](https://github.com/itohio/EasyRobot).
