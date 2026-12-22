---
title: "An ESP32-S3 camera in TinyGo: OV3660, PSRAM, USB frames"
date: 2026-12-22T22:45:00+02:00
draft: false
slug: esp32-s3-camera-tinygo
description: "A camera driver, an 8 MB PSRAM driver and a USB webcam for the XIAO ESP32-S3 Sense, in TinyGo with no ESP-IDF, and why the code is on a branch, not main."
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

My first picture from the ESP32-S3 camera was a room: a window with white blinds, a wall, a cable, with some green smear on the wall where the colour was wrong. TinyGo had no driver for this camera and none for the memory it needs, so everything between the sensor and that picture is code I had to write. This post is that story, with the numbers from my board.

One thing before the rest: this code is on a branch of [EasyRobot](https://github.com/itohio/EasyRobot) called `esp32cam`, and it is not merged into main. I paused it a while ago and main has moved a long way since. The links and the try-it below point at the branch's last version.

<div><a href="path.svg"><img src="path.svg" width="640" height="850" loading="lazy" title="Diagram: from sensor to host. Tap for full size." alt="Diagram of the path from sensor to host: the OV3660 sends pixels on eight data lines, LCD_CAM and a GDMA channel write them into RAM or PSRAM, the firmware cuts the image into chunks with a CRC-32 each, USB serial carries them, and a host tool checks every chunk and shows the picture"></a></div>

*Diagram: the path of one image. Tap for full size.*

> Preview note, removed before publishing: image comes from an ESP32 capture: the first frame, 320 by 240, the room with the window and the blinds. Slot 1.

## The board, and a sensor I did not expect

The board is a Seeed XIAO ESP32-S3 Sense: an ESP32-S3 with 8 MB of PSRAM in the package, 8 MB of flash, and a camera on an expansion board. It has no USB-to-serial chip. The USB port is the chip's own USB Serial/JTAG, and that is the only wire to the host.

The camera is an OV3660, not the OV2640 that earlier units of this board carry. I did not know that until I asked it. The only device that answers on the camera's SCCB bus is at address 0x3C, and its id registers read 0x36 and 0x60, which is the OV3660. Nothing answers at 0x30, where an OV2640 would be. The camera's eight data lines, clock and sync signals can be any GPIO, because they go through the chip's GPIO matrix into the LCD_CAM peripheral; the board package in EasyRobot holds the pin map.

The pin map is in `drivers/esp32s3/xiaosense/board.go` on the branch. The capture runs on GDMA channel 1 and leaves channel 0 to other drivers.

## What TinyGo did not have

TinyGo 0.43 builds for this chip, and it has the USB Serial/JTAG console, I2C, the register definitions for LCD_CAM, and the chain of GDMA descriptors that its I2S uses. It has no camera driver, no OV3660 driver and no PSRAM support. Those three are what the branch adds, without ESP-IDF.

## A frame by DMA

The ESP32-S3 captures a camera with LCD_CAM in its camera mode, which clocks bytes in from the data lines, and a GDMA channel that writes them into memory through a chain of descriptors. The CPU does nothing while a frame arrives. My first working version was a probe: 320 by 240 in YUV422, 153,600 bytes a frame, sent over the USB console in the same framed format my K210 camera uses, which I wrote about in [the UnitV post](/blog/unitv-k210-camera-tinygo/). The frames arrived with their CRCs intact, and one of them is the room from the top of this post.

Then a ring of two buffers, so that a new frame is captured while the last is read. In my probe code every frame came through complete at 11.10 frames a second, which is the sensor's own rate at those settings. Streaming over USB at 320 by 240 in colour runs at 5.41 images a second, 812 KB a second at the host, and a five-minute stream had no CRC error, no dropped image and no lost chunk. The firmware sends every other sensor frame on purpose.

## Eight megabytes with no ESP-IDF

The chip's internal RAM holds about 300 KB of a JPEG. A 2048 by 1536 picture needs more, and the chip has 8 MB of octal PSRAM that TinyGo cannot use. I wrote a driver for it. It maps 8 MB at 0x3D800000 and passes an address-line test and a full-size pattern test with no errors, also after a reset. The first run found a mistake of mine, which I fixed on the board.

Capturing into PSRAM is where the cache bites. The CPU reads PSRAM through a cache, and the DMA writes behind its back, so the driver writes back and invalidates the buffer's cache lines before the DMA, and invalidates the part that arrived after it. That is the PSRAM branch of `Capture` in `drivers/camera/camera_esp32s3.go`.

The cache maintenance is needed, and a control run shows it works. With it, the `psramjpeg` example captures 2048 by 1536 JPEGs from the OV3660 straight into a PSRAM buffer, and a capture takes about a quarter of a second. The example's setup, from `drivers/esp32s3/xiaosense/examples/psramjpeg/main.go`, lines 40 to 42 and 51 to 57, with a cut between them:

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

The full-size pictures stream over USB with no CRC error. I have not looked at what they show, so I do not claim a recognisable picture from the full-resolution path.

Dark rooms taught me one more thing. At JPEG quality 10 in a dark room, some captures came back with every byte repeated four times. At quality 25 and 40 the frames were good. I do not know the cause, which may be in the sensor. My rule is to keep the quality number at 25 or higher in the dark, and the client I wrote refuses lower.

> Preview note, removed before publishing: image comes from an ESP32 capture: a full 2048 by 1536 JPEG taken through the PSRAM buffer, shown at full size. Slot 2.

## The wire that tore my chunks

A webcam needs a wire. The example `webcam` sends the pictures over the USB serial port in the frame format, and it carries its own writer. TinyGo 0.43's USB Serial/JTAG `Write` drops bytes once the chip's FIFO stays full for about 50,000 polls, and a dropped byte tears a chunk and fails its CRC on the host. The writer, `usbWriter` in `drivers/esp32s3/xiaosense/examples/webcam/main.go`, retries while the host drains the FIFO, and gives up after half a second without progress.

## A webcam

With the pieces in place the `webcam` example is a small webcam on a USB wire: it sends one picture when asked, or pictures back to back. The commands are text lines: a picture, start and stop a stream, size, quality, exposure, gain, white balance and mirror. There is no radio in it. This is how fast it goes, in JPEG at quality 30:

<div><a href="fps.svg"><img src="fps.svg" width="640" height="490" loading="lazy" title="Chart: frames a second by image size. Tap for full size." alt="Bar chart of the webcam example by image size at JPEG quality 30: 2048 by 1536 gives 2.8 frames a second, 1600 by 1200 gives 4.6, and 1024 by 768, 800 by 600 and 640 by 480 each give 9.3"></a></div>

*Chart: frames a second by image size. Tap for full size.*

The biggest size is limited by the sensor's JPEG timing and about 1 MB a second over USB. The 9.3 frames a second looks like the rate of the sensor's binned mode. A browser using Web Serial read 513 KB a second from it.

Exposure and gain read back what I set: 40,000 µs reads 39,905 µs, and doubling the exposure raises the brightness of a flat patch by a factor of 1.93. The view of this camera looks narrow. The scaled mode already covers the sensor's whole 2048 by 1536 array, and a window is 6.4 times narrower, so I think what I see is the lens on a small sensor, not a setting.

> Preview note, removed before publishing: image comes from an ESP32 capture: the same scene in the scaled mode and in a centre window, side by side, to show the field of view. Slot 3.

## Where it stands

Merging means moving the code to main's `x/devices/camera` paths, because I moved the camera packages there after parking the branch. I have not done it.

It has no Wi-Fi, so no streaming over the air, and no neural network on this chip.

## Try it

You need an XIAO ESP32-S3 Sense to see a picture. Without one you can build the firmware and run the tests. This starts from a clone of the branch's last version:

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

With TinyGo 0.43.0 the `webcam`, `psramjpeg`, `camid`, `controls` and `frame` examples build, and the tests pass. To see the picture, flash `webcam.bin` and use the browser client in `cmd/camclient`, or `cmd/camframe` on the host, which decodes the frame stream into images. Those two host steps need a board, and I have not run them.

## Related

The K210 side of the same frame format is in [the UnitV post](/blog/unitv-k210-camera-tinygo/), and the neural-network side of that chip is in [the K210 kernels post](/blog/k210-neural-networks-tinygo/).
