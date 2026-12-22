---
title: "An ESP32-S3 camera in TinyGo: OV3660, PSRAM, USB frames"
date: 2026-12-22T22:45:00+02:00
draft: false
slug: esp32-s3-camera-tinygo
description: "A camera driver, an 8 MB PSRAM driver and a USB webcam for the XIAO ESP32-S3 Sense, all in TinyGo with no ESP-IDF: what I measured, and why the code is still on a branch."
thumbnail: "thumbnail.png"
codeMaxLines: 30
author: admin
categories:
 - Technology
 - Hardware
tags:
 - TinyGo
 - ESP32-S3
 - Camera
 - PSRAM
 - EasyRobot
 - Embedded
---

My first picture from the ESP32-S3 camera was a room: a window with white blinds, a wall, a cable, with some green smear on the wall where the colour was still wrong. TinyGo had no driver for this camera and none for the memory it needs, so everything between the sensor and that picture is code I had to write. This post is that story, with the numbers I measured on one board.

One thing before the rest: this code is on a branch of [EasyRobot](https://github.com/itohio/EasyRobot) called `esp32cam`, and it is not merged into main. I paused it in mid-November and main has moved a long way since. The links and the try-it below point at the branch's last version, and I say again at the end what that means.

<div><a href="path.svg"><img src="path.svg" width="640" height="850" loading="lazy" title="Diagram: from sensor to host. Tap for full size." alt="Diagram of five stages from top to bottom and a host tool: the OV3660 sensor sends pixels on eight data lines, the LCD_CAM peripheral and a GDMA channel write them into a buffer in internal RAM or in PSRAM, the firmware cuts the image into frame format v1 chunks with a CRC-32 each, the USB serial port carries them, and a host tool checks every chunk and shows the picture"></a></div>

*Diagram: the path of one image. Tap for full size.*

> Preview note, removed before publishing: image comes from an ESP32 capture: the first frame, 320 by 240, the room with the window and the blinds. Slot 1.

## The board, and a sensor I did not expect

The board is a Seeed XIAO ESP32-S3 Sense: an ESP32-S3 with 8 MB of PSRAM in the package, 8 MB of flash, and a camera on an expansion board. It has no USB-to-serial chip. The USB port is the chip's own USB Serial/JTAG, and that is the only wire to the host.

The camera is an OV3660, not the OV2640 that earlier units of this board carry. I did not know that until I asked it. The only device that answers on the camera's SCCB bus is at address 0x3C, and its two id registers, 0x300A and 0x300B, read 0x36 and 0x60, four times in a row. Nothing answers at 0x30, where an OV2640 would be. The board package in EasyRobot holds the pin map. The camera's eight data lines, clock and sync signals can be any GPIO, because they go through the chip's GPIO matrix into the LCD_CAM peripheral:

```go
var CameraPins = camera.Pins{
	D:     [8]machine.Pin{machine.GPIO15, machine.GPIO17, machine.GPIO18, machine.GPIO16, machine.GPIO14, machine.GPIO12, machine.GPIO11, machine.GPIO48},
	PCLK:  machine.GPIO13,
	VSYNC: machine.GPIO38,
	HREF:  machine.GPIO47,
	XCLK:  machine.GPIO10,
	SDA:   machine.GPIO40,
	SCL:   machine.GPIO39,
	DMA:   1,
}
```

That is `drivers/esp32s3/xiaosense/board.go` on the branch, lines 18 to 27. The capture runs on GDMA channel 1 and leaves channel 0 to other drivers.

## What TinyGo did not have

Before writing anything I checked what TinyGo 0.43 gives this chip. It builds, it has the USB Serial/JTAG console, I2C, the register definitions for LCD_CAM, and the GDMA descriptors that its I2S uses. It has no camera driver, no OV3660 driver and no PSRAM support. Those three are what the branch adds, without ESP-IDF.

## A frame by DMA

The ESP32-S3 captures a camera with LCD_CAM in its camera mode, which clocks bytes in from the data lines, and a GDMA channel that writes them into memory through a chain of descriptors. The CPU does nothing while a frame arrives. My first working version was a probe: 320 by 240 in YUV422, 153,600 bytes a frame, sent over the USB console in the same framed format my K210 camera uses, which I wrote about in [the UnitV post](/blog/unitv-k210-camera-tinygo/). Five frames out of five arrived with their CRCs intact, and the fourth is the room from the top of this post.

Then a ring of two buffers, so that a new frame is captured while the last is read. In three runs of 100 frames, every frame was complete, none was bad and no vertical sync was missed, at 11.10 frames a second, which is the sensor's own rate at those settings. Both of those results are from my probe code, written before the driver took its final form, so they show that the hardware path works, not that the driver on the branch does the same.

A five-minute test of the streaming over USB at 320 by 240 in colour gave 1,625 images with no CRC error, no dropped image and no lost chunk. That is 5.41 images a second at the host and 812 KB a second. The firmware sends every other sensor frame on purpose: 5.43 a second of the sensor's 11.10. It is one run of five minutes. I make no claim past it.

## Eight megabytes with no ESP-IDF

The chip's internal RAM holds about 300 KB of a JPEG. A 2048 by 1536 picture needs more, and the chip has 8 MB of octal PSRAM that TinyGo cannot use. I wrote a driver for it. It identifies the part, vendor 0x0D, which is AP Memory, maps 8 MB at 0x3D800000, and passed an address-line test with 0 errors and a full-size pattern test with two seeds, 0 errors, then did the same after a second reset. It passed on the second attempt: the first run found a mistake of mine, which I fixed on the board.

Capturing into PSRAM is where the cache bites. The CPU reads PSRAM through a cache, and the DMA writes behind its back, so the driver writes back and invalidates the buffer's cache lines before the DMA, and invalidates the part that arrived after it. This is the branch of `Capture` that does it, in `drivers/camera/camera_esp32s3.go`, lines 266 to 281:

```go
	case inDMARAM(buf[:n]):
	case c.ext == nil || p&(cacheLine-1) != 0:
		return Frame{}, ErrBufAlign
	default:
		// PSRAM: the chain covers whole cache lines, so invalidating the
		// received part never drops a line the CPU wrote outside it.
		if jpeg {
			n &^= cacheLine - 1
		} else {
			n = (n + cacheLine - 1) &^ (cacheLine - 1)
		}
		if cap(buf) < n || c.ext.WritebackInvalidate(buf[:n:n]) != nil {
			return Frame{}, ErrBufAlign
		}
		ext = true
	}
```

The cache maintenance is needed, and a control run shows it works. With it, the `psramjpeg` example captures 2048 by 1536 JPEGs from the OV3660 straight into a PSRAM buffer, 790 KB at that size in the example. They reach 556 KB at quality 10, and a capture takes 253 to 286 ms. The example's setup, from `drivers/esp32s3/xiaosense/examples/psramjpeg/main.go`, lines 40 to 42 and 51 to 57, with a cut between them:

```go
	cfg := camera.Config{Mode: sensor.Mode{Resolution: sensor.Resolution{W: 2048, H: 1536}, Format: sensor.JPEG}}
	arena := psram.NewArena(r)
	buf, err := arena.Alloc(camera.JPEGBufSize(cfg)) // 790 KB for 2048×1536
// …
	cam, err := camera.Open(cfg, xiaosense.CameraPins)
	for err != nil {
		println("psramjpeg: open:", err.Error())
		time.Sleep(time.Second)
		cam, err = camera.Open(cfg, xiaosense.CameraPins)
	}
	cam.SetCacheSync(psram.Cache{})
```

I streamed 11 of those pictures over USB, with no CRC error: 3 were dark, 3 were a control run without sync and 5 were bright. Be careful what that proves. It shows that the decode, the size and the CRC work. I did not check the scene, so I do not claim a recognisable picture from the full-resolution path.

Dark rooms taught me one more thing. At JPEG quality 10 in a dark room, some captures came back with every byte repeated four times. At quality 25 and 40, 40 frames out of 40 were good. I do not know the cause, which may be in the sensor. My rule is to keep the quality number at 25 or higher in the dark, and the client I wrote refuses lower.

> Preview note, removed before publishing: image comes from an ESP32 capture: a full 2048 by 1536 JPEG taken through the PSRAM buffer, shown at full size. Slot 2.

## The wire that tore my chunks

A webcam needs a wire. The example `webcam` sends the pictures over the USB serial port in the frame format, and it carries its own writer. TinyGo 0.43's USB Serial/JTAG `Write` drops bytes once the chip's FIFO stays full for about 50,000 polls, and a dropped byte tears a chunk and fails its CRC on the host. The writer retries while the host drains the FIFO, and gives up after half a second without progress. From `drivers/esp32s3/xiaosense/examples/webcam/main.go`, lines 45 to 69:

```go
// usbWriter writes to the USB serial port, retrying while the host drains
// the FIFO: TinyGo 0.43's USB-Serial/JTAG Write drops bytes once the FIFO
// stays full for ~50,000 polls, which tears chunks (CRC failures on the
// host). It gives up after 500 ms without progress.
type usbWriter struct{}

func (usbWriter) Write(p []byte) (int, error) {
	done := 0
	deadline := time.Now().Add(500 * time.Millisecond)
	for done < len(p) {
		k, err := machine.Serial.Write(p[done:])
		done += k
		if err == nil {
			continue
		}
		if k > 0 {
			deadline = time.Now().Add(500 * time.Millisecond)
		}
		if time.Now().After(deadline) {
			return done, err
		}
		time.Sleep(time.Millisecond)
	}
	return done, nil
}
```

## A webcam

With the pieces in place the `webcam` example is a small webcam on a USB wire: it sends one picture when asked, or pictures back to back. The commands are text lines: a picture, start and stop a stream, size, quality, exposure, gain, white balance and mirror. There is no radio in it. This is how fast it goes, in JPEG at quality 30:

<div><a href="fps.svg"><img src="fps.svg" width="640" height="490" loading="lazy" title="Chart: frames a second by image size. Tap for full size." alt="Bar chart of the webcam example by image size at JPEG quality 30: 2048 by 1536 gives 2.8 frames a second, 1600 by 1200 gives 4.6, and 1024 by 768, 800 by 600 and 640 by 480 each give 9.3"></a></div>

*Chart: frames a second by image size. Tap for full size.*

The biggest size is limited by the sensor's JPEG timing and about 1 MB a second over USB. The 9.3 frames a second looks like the rate of the sensor's binned mode, which is an inference. A browser using Web Serial read 513 KB a second from it.

Exposure and gain have read-back. With gain at 8.0, a manual exposure of 39.9 ms and one of 79.9 ms gave a flat patch whose mean brightness differed by a factor of 1.93, where 2 is expected and I allowed 15 percent. Set 40,000 µs and the sensor reads 39,905 µs, set 80,000 µs and it reads 79,925 µs. The view of this camera looks narrow. The scaled mode already covers the sensor's whole 2048 by 1536 array, and a window is 6.4 times narrower, so what I see is the lens on a small sensor, not a setting. The lens is my inference from third-party notes. Only the window ratio is measured.

> Preview note, removed before publishing: image comes from an ESP32 capture: the same scene in the scaled mode and in a centre window, side by side, to show the field of view. Slot 3.

## Where it stands

All of this is a branch. `esp32cam` is on GitHub and its code builds, but it is not merged. Since I parked it, I have moved the camera packages in main from `drivers/camera` to `x/devices/camera`, and the branch still uses the old paths, so merging it is real work. I did not do it. I also paused it at a state a reviewer had not seen as a whole: the driver patches were reviewed and accepted with small fixes, the webcam example and its browser client needed two fixes, one of them a missing check of where a request comes from, and both are in the branch, and I have no review of the final version as one piece.

What it does not do: no Wi-Fi, so no streaming over the air, and no neural network on this chip. The ticket for YOLO on the ESP32-S3 is blocked.

## Try it

You need an XIAO ESP32-S3 Sense to see a picture. Without one you can still build the firmware and run the tests. This starts from a clone of the branch's last version:

```sh
git clone \
https://github.com/itohio/EasyRobot
cd EasyRobot
git checkout \
64559cccbd4299c2fc82724f03a85aaadd277eb5
go test ./drivers/camera/... \
  ./drivers/esp32s3/...
cd drivers/esp32s3/xiaosense
cd examples/webcam
tinygo build \
  -target=xiao-esp32s3 \
  -o webcam.bin .
```

In a clean copy of that version with TinyGo 0.43.0, the `webcam`, `psramjpeg`, `camid`, `controls` and `frame` examples all build, and the tests of the camera, frame, sensor, OV2640, OV3660, PSRAM and webcam-command packages pass. To see the picture, flash `webcam.bin` and use the browser client in `cmd/camclient`, or `cmd/camframe` on the host, which decodes the frame stream into images. I have not run those two host steps again for this post.

## What is next

Real pictures. This post waits for captures from the board, and the notes above mark where they go. After that, bringing the branch up to main and giving it the review it never got. If you want the K210 side of the same frame format, it is in [the UnitV post](/blog/unitv-k210-camera-tinygo/), and the neural-network side of that chip is in [the K210 kernels post](/blog/k210-neural-networks-tinygo/).
