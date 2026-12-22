---
title: "A Tufty 2040 badge UI in TinyGo with tinygui"
date: 2026-12-18T01:10:00+02:00
draft: false
slug: tinygui-tufty-badge
description: "A Pimoroni Tufty 2040 badge running a 320x240 UI in TinyGo with tinygui: 13 pages and live demos, drawn in three bands, built from a fresh clone."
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

> **Preview note, removed before publishing:** this draft describes the badge firmware at tufty commit 770ea04, and two points are out of date against tufty's pushed `main`, c719710 (a fast-forward of 770ea04); a third is still true there but will change.
>
> - **Bands.** The draft says three bands of 80 rows (a 51,200-byte buffer) in the description, the section "Three bands instead of a frame buffer", the code block and the frame-hash test. At c719710 a frame is drawn in five bands of 48 rows, a 30.7 KB buffer: `app/band.go:8` (`BandRows = ScreenH / 5`) and `main_tufty2040.go:31` (`const bandRows = app.BandRows`). Source: pushed c719710, "Boot with the IMU: 48-row bands on the pushed main". The three 80-row bands ran out of heap at boot with the IMU on.
> - **Frame rate.** The draft says 13 to 21 frames a second. That was measured before the IMU and the boot fix. The pushed c719710 image was booted on the badge with the IMU on and its stats page 13 showed 16 fps and 34 KiB free (`TG-TUFTY-MAINFIX-BOOT-1.md:37`); no other page was measured on it. Separately, an unpushed session image (30-row bands, DMA swap, Scope page) measured Demos 7, Scope 11, Life 12 and Dash 13 fps with the IMU on (`TG-TUFTY-BOOTOOM-2.md:53`). That image is not pushed code and the Scope page is not on `main`, so those four figures are not claims for this post.
> - **Screen DMA (still true, will change).** The draft describes the panel driver as it is pushed: PIO0 state machine 0 fed by DMA channel 10 through raw DMA registers (`board/lcd.go:35-38, 54-60` at c719710). The swap to EasyRobot's DMA device is not pushed yet; it waits for tinygui's BOARD-2.
>
> Every link and the clone block in this draft still pin 770ea04. The article is updated to the pushed code and to his photos before it is published.

**TinyGo is Go for tiny spaces. tinygui is UI for tiny spaces.** This is the first of a few posts about tinygui, my UI library for small screens, and it starts on a Pimoroni Tufty 2040 badge: an RP2040 with 264 KB of RAM and a 320×240 colour screen.

The badge program is [tinytufty2040](https://github.com/itohio/tinytufty2040). It is a home page of live demos plus a showcase of tinygui's widgets, layouts and overlays, and every page is built when the badge starts, so nothing is allocated afterwards. The code below is from the commit [770ea04](https://github.com/itohio/tinytufty2040/tree/770ea040b1168894fb457492548f9337a51e9f32), and each snippet links to its place in it.

<div>
<a href="stack.svg"><img src="stack.svg" width="1100" height="600" loading="lazy" title="Diagram: the badge firmware, input and output. Tap for full size." alt="Diagram of the badge firmware: five buttons and the USB serial console come in through button.poll and App.Press to a ui.Navigator on each page; the pages draw into an 80-row RGB565 framebuffer band, which board/lcd.go pushes to the ST7789 with PIO and DMA"></a>
</div>

## What is on the badge

The tab bar runs along the top, and these are its pages, in order: **Demos, Dash, Gauge, Ctrl, Image, Flow, List, Log, Life, Water, Fire, Pong, Boids**. That is 13 pages. If an MPU6050 motion sensor is wired to the badge's debug pads, a **Calib** page goes first and a **Motion** page goes last, which makes 15.

- **Demos** is the home page: a tile for each demo, which opens full screen.
- **Dash, Gauge, Ctrl, Image, Flow, List** and **Log** are the tinygui showcase: widgets, layouts and overlays. The Log page writes a line for every button press, such as `press a` or `press up long`.
- **Life, Water, Fire, Pong** and **Boids** are the demos. Life is Game of Life with ageing cells, Water is the particle liquid from my [EasyRobot](https://github.com/itohio/EasyRobot) library, and Boids is a flock in a box that the badge's tilt or the buttons turn and shake.

![Animated picture of the Demos home page on the badge: a grid of tiles for Life, Water, Fire, Pong and Boids, with dots, bars and a flock moving inside them and a speed control below](badge-demos.gif "The Demos home page on my badge: a tile for each demo, Life, Water, Fire, Pong and Boids, all moving.")

![Animated picture of the Dash page on the badge: a running clock, the battery voltage, a line of light sensor history, a battery bar and a light bar, and bars for button presses](badge-dash.gif "The Dash page: a running clock, the battery voltage, the light sensor with its history as a line, and the button presses as bars.")

![Animated picture of the badge showing seven pages in turn, each for about a second: Scope, Gauge, Ctrl, Image, Flow, List and Log](badge-tour.gif "A quick tour on my badge: Scope, Gauge, Ctrl, Image, Flow, List and Log. The Scope page is on tufty's tufty-light-scope branch, not on main.")

![Animated picture of the Pong page on the badge with its settings, then Pong full screen with two paddles, the score and the ball in play](badge-pong.gif "The Pong page, and then Pong full screen: two paddles, the score and the ball in play.")

![Animated picture of the Fire demo full screen on a badge held at an angle: orange and yellow flames that lean and flow as the badge tilts](badge-fire.gif "Fire, full screen. The flames lean and flow as I tilt the badge.")

When the badge powers up, a gopher animation plays, and then the app opens on Boids. A button press or a serial command skips the gopher.

![Animated picture of my Tufty 2040 badge on a cutting mat: the screen is dark, then shows a gopher and the word TinyGo, then the Boids page with its tab bar, a settings list and a footer line that reads build dmaer/cb92fcf+ and 14fps](badge-boot.gif "Power-up on my badge: the gopher, then the Boids page. The footer names the build, dmaer/cb92fcf+, at 14 fps. It is a later build than the code described in this post, and it is not pushed yet.")

## How it is put together

The program has two halves. The `app` package is the whole UI and the demos, and it has no board code in it, so it runs in a simulator on a computer as well as on the badge. The board files hold what only the badge has: the screen driver, the buttons, the motion sensor and the serial console.

tinygui is the middle. In `app` and the board files, the root `tinygui` package (`ui`) is imported by 21 files, `widget` by 11, `layout` by 10, `fb` by 8, `container` by 7, `animation` by 2 and `draw` by 1. The chip-specific code is not tinygui's, and I kept it that way: the board driver, the button polling and the console are in the badge's repository.

Getting the screen onto the badge needs one piece of tinygui first, and that is the next section.

## Three bands instead of a frame buffer

A full 320×240 frame in 16-bit colour is 153,600 bytes, which is more than half of the RP2040's RAM. The code has a comment about it: a full-frame buffer left about 45 KB of heap and ran out of memory. Two 120-row bands still ran out, when the PNG decoder met a fragmented heap on the Image page.

So the frame is drawn in three bands of 80 rows into one 51,200-byte buffer. The widgets draw into the band at memory speed, and each band is pushed to the panel in one go, so there is no clear-then-draw flicker. This is the whole setup ([main_tufty2040.go, lines 31-33 and 55-62](https://github.com/itohio/tinytufty2040/blob/770ea040b1168894fb457492548f9337a51e9f32/main_tufty2040.go#L31-L62)):

```go
const bandRows = app.ScreenH / 3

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

The driver itself ([board/lcd.go](https://github.com/itohio/tinytufty2040/blob/770ea040b1168894fb457492548f9337a51e9f32/board/lcd.go)) talks to the ST7789 over an 8-bit parallel bus on GPIO14 to GPIO21, with the write strobe on GPIO12. Commands are bit-banged. The pixels go through state machine 0 of the RP2040's PIO0 block, fed by DMA channel 10, at 80 ns a byte. The panel is mounted upside down on the badge, so the driver rotates it by 180 degrees.

## One frame

The main loop polls the buttons on every pass. Every 33 ms it runs a frame: the app updates, and then for each of the three bands it draws into the buffer and pushes the band ([main_tufty2040.go, lines 134-182, with cuts](https://github.com/itohio/tinytufty2040/blob/770ea040b1168894fb457492548f9337a51e9f32/main_tufty2040.go#L134-L182)):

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
		hw.SetBacklight(80)
		// …
	}
}
```

The 33 ms is `frameTime`, so it is a target of about 30 frames a second. On my badge it runs at 13 to 21 frames a second, depending on the screen. The backlight stays off until the first full frame has been pushed, and then it comes on at 80 percent.

![Animated picture of the Boids page on the badge: a few dots flock across the dark area beside the settings list, and the footer shows the button hints and 13fps](badge-boids.gif "The Boids page running, with the frame rate in the footer: 13 fps here, on the later build above.")

![Animated picture of the Boids page while a hand tilts the badge to one side and back: the white dots of the flock move across the screen as the badge moves](badge-tilt.gif "Boids reacting, as I tilt the badge in my hand. The footer reads 12 fps; this clip does not show which build is running.")

<div>
<a href="frame.svg"><img src="frame.svg" width="1100" height="360" loading="lazy" title="Diagram: one frame, not to scale. Tap for full size." alt="Diagram of one frame as a timeline that is not to scale: Update, then three times a Draw into the band buffer followed by a Push of that band, then the buttons are polled until the next frame is due"></a>
</div>

## Buttons

The badge has five buttons. The board code polls their pins, and turns pin levels into presses for the app: a press that is held for 500 ms or longer is a long press, and the UP and DOWN buttons repeat every 120 ms while held ([badge_tufty2040.go, lines 134-173](https://github.com/itohio/tinytufty2040/blob/770ea040b1168894fb457492548f9337a51e9f32/badge_tufty2040.go#L134-L173)):

```go
const (
	holdTime   = 500 * time.Millisecond
	repeatTime = 120 * time.Millisecond
)

func newButton(pin machine.Pin, id app.Button, repeat bool) *button {
	pin.Configure(machine.PinConfig{Mode: machine.PinInputPulldown}) // active high
	return &button{pin: pin, id: id, repeat: repeat}
}

func (b *button) poll(a *app.App, now time.Time) {
	pressed := b.pin.Get()
	switch {
	case pressed && !b.down:
		b.down, b.since, b.rep = true, now, now
		if b.repeat {
			a.Hold(b.id, true)
			a.Press(b.id, false)
		}
	case pressed && b.down && b.repeat:
		if now.Sub(b.since) >= holdTime && now.Sub(b.rep) >= repeatTime {
			b.rep = now
			a.Press(b.id, true)
		}
	case !pressed && b.down:
		b.down = false
		if b.repeat {
			a.Hold(b.id, false)
		} else {
			a.Press(b.id, now.Sub(b.since) >= holdTime)
		}
	}
}
```

`App.Press(id, long)` is all the app knows about the hardware. The USB serial console feeds the same `Press`, which is why a press from the keyboard and a press on the badge write the same line on the Log page.

## Pages as data

Each page is a tinygui widget tree with its own `ui.Navigator` for focus and activation, and the list of pages is plain data. The tab bar and the Demos tiles come from it ([app/app.go, lines 272-278 and 299](https://github.com/itohio/tinytufty2040/blob/770ea040b1168894fb457492548f9337a51e9f32/app/app.go#L272-L299)):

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

`container.NewPages` holds the pages, and at the end of setup `BuildAll` builds every one of them, so no page is built, and nothing allocated, while the badge is running.

## No allocation after setup

That last claim is a test, not a promise. `TestDemoAllocatesOnlyInSetup` builds the real firmware with `tinygo build -target=tufty2040 -print-allocs=github.com/itohio/tinytufty2040 .` and fails if the compiler reports a heap allocation outside setup. It passes in a fresh clone at this commit, and it takes about 15 seconds.

Three more tests count `malloc` calls per frame: `TestPagesDrawFramesWithoutAllocating`, `TestMenuRoundAllocatesNothing` and `TestEffectsRunWithoutAllocating`. All three pass. They run on the computer, not on the badge; only the build and the allocation check above use TinyGo.

## Pictures that cannot drift

The firmware has a test, `TestFramesKeepTheirPixels`, that draws 29 frames, three 80-row bands each, from the Calibration and Motion pages, and compares an FNV-64a hash of every band against `app/testdata/frames.txt`. A change that moves a pixel or a colour on those pages fails it.

## Size, and build it yourself

I built it from a fresh clone at the commit above:

```sh
ORG=https://github.com/itohio
git clone $ORG/tinytufty2040
cd tinytufty2040
git checkout \
770ea040b1168894fb457492548f9337a51e9f32
GOWORK=off GOFLAGS=-mod=readonly \
  tinygo build -target=tufty2040 \
  -stack-size=6KB -size short \
  -o tufty.uf2 .
```

TinyGo reported this:

```
   code    data     bss |   flash     ram
 386232      12   61580 |  386244   61592
```

That is 386,244 bytes of flash, about 377 KiB, and 61,592 bytes of RAM, about 60 KiB, of the 264 KB the README gives for the chip. The `.uf2` file is 772,608 bytes, with the MD5 `2dd05d137e86d46c707649e05d2a9f22`. It needs no sibling checkouts of tinygui or EasyRobot: `go.mod` points at the published tinygui.

To get it onto the badge, the usual RP2040 way works: hold BOOTSEL, plug it in, and copy the `.uf2` to the drive that appears.

If you have no badge, the same checkout runs the UI on a computer. This writes PNG frames of a scripted tour of the pages into `shots/`:

```sh
GOWORK=off GOFLAGS=-mod=readonly \
  go run ./sim -out shots
```

In a fresh clone at this commit it ran without errors and wrote 50 frames, each 320 × 240.

## What tinygui did, and what it did not

The badge firmware holds no copy of tinygui's UI code. The scaled font and the rectangle helpers that used to be copies are gone, replaced by `draw.ScaledFont` and `ui.FillRect`. One three-line mirror remains, in the host simulator, because the function it mirrors exists only under TinyGo.

What tinygui does not do is the chip: the screen driver, the buttons and the serial console stay in the badge's repository.

## What is next

More tinygui posts will follow in this series. If you want the TinyGo side of the audio and DSP work I do on the same chip, the [lofi noise pedal](/blog/lofi-noise-pedal/) post covers PIO, DMA and two cores on an RP2040. The libraries are on GitHub: [tinygui](https://github.com/itohio/tinygui) and [EasyRobot](https://github.com/itohio/EasyRobot).
