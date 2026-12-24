---
title: "A K210 camera in TinyGo: capture, serial frames, a web page"
date: 2026-12-22T22:20:00+02:00
draft: false
slug: unitv-k210-camera-tinygo
description: "Getting a picture out of an M5Stack UnitV (K210, OV2640) with TinyGo: capture a frame, send it over a CRC-checked serial protocol, and draw it in one HTML file."
thumbnail: "thumbnail.png"
codeMaxLines: 40
author: admin
categories:
 - Technology
 - Hardware
tags:
 - TinyGo
 - K210
 - UnitV
 - Camera
 - EasyRobot
 - Embedded
---

The first picture my UnitV ever gave me was black: every pixel was zero. The camera was alive, the sensor answered on its bus, and the K210 said it had captured a frame, but the frame was all zeros. This post is about what fixed that, and about everything I built after it so that I could look at a picture from a K210 running TinyGo: the capture, a small framed protocol that carries the image over a serial wire, and a web page in one HTML file that draws it. The code is in [EasyRobot](https://github.com/itohio/EasyRobot).

I will also say where it stops. The YOLOX detector that was meant to draw boxes on those pictures sent one frame every 38.8 seconds in the last build that ran. The code on main no longer starts it: it runs out of memory while loading the model. The faster SSD detector sends boxes for every camera frame, but no image. All of it is below, with numbers.

<div><a href="path.svg"><img src="path.svg" width="640" height="700" loading="lazy" title="Diagram: the path of one image." alt="Diagram of five stages: the OV2640 gives a 320 by 240 RGB565 image of 153,600 bytes, the K210 DVP captures it in 57.3 milliseconds, the encoder cuts it into 38 chunks, the serial port at 115200 baud takes 13.4 seconds for an image, and one HTML file checks every chunk and draws it"></a></div>

![A dark, grainy camera picture from the UnitV with a green box labelled chair 55.1% over its right half. A line under the picture says the boxes are from frame 125 and the picture is frame 101, 24 frames older.](unitv-detector-frame-664.jpg "One detector frame from a capture of the UnitV, replayed in my viewer page. The box is the detector's output for frame 125, drawn over the picture of frame 101. The picture is from a test build that also sends it over a faster serial port; the stream on main sends only the boxes. The run is still being tuned.")

## The board and its camera

The board is an M5Stack UnitV: a K210 with an OV2640 sensor. The sensor answers on the camera bus at address 0x30 with product id 0x26, which is how I know it is an OV2640. TinyGo can target the K210, and the camera code is a small device in EasyRobot, in `x/devices/camera`, with a K210 backend that drives the chip's DVP, the digital video port.

## A picture of zeros

The DVP wrote only zero bytes. The sensor was configured, the capture finished, and every byte in the buffer was 0. The reason was one bit. The DVP's eight data inputs are the same pins as the chip's first SPI port, and a system-control bit routes them to the DVP. Until that bit was set, the DVP read nothing. This is the line that fixes it, from `x/devices/camera/k210dvp/dvp_k210.go`, lines 76 to 79:

```go
	// The DVP's eight data inputs are the SPI0 D0–D7 pins; this routes them
	// to the DVP (SDK sysctl_set_spi0_dvp_data). Without it every pixel
	// reads 0 (observed on the UnitV).
	kendryte.SYSCTL.MISC.SetBits(kendryte.SYSCTL_MISC_SPI_DVP_DATA_ENABLE)
```

With the bit set, I made the sensor produce colour bars, and they arrived in the right order: white, yellow, cyan, green, magenta, red, blue, black, each flat to within three levels in its interior.

## Capturing a frame

The camera API is two calls. `k210dvp.Open` identifies the sensor and sets up the capture path, and `Capture(buf)` fills a buffer you own and returns a frame that points into it. The frame is valid until the next `Capture`, and capture does not allocate. The first frame after `Open` is taken before the exposure has settled and comes out saturated, so a program should throw some frames away. The example firmware throws away ten.

The example's camera loop, in `drivers/unitv/examples/yolo/main.go`, opens the camera, throws away ten frames while the auto exposure settles, then captures, runs the detector and sends the frame and what it found, over and over.

I use QVGA, 320 by 240, in RGB565, little-endian: 153,600 bytes a frame. That is what the detector wants, and it is also what the page shows, so the picture is what the detector saw. On my board a capture takes 57.3 ms, which is 15.2 frames a second. The sensor's own scaled planar output is faster, 32.8 ms, the sensor's frame period, but it is not the format I send.

## A serial wire that survives noise

A 154 KB frame has to leave through a UART. I wanted a format a receiver can pick up in the middle of a stream, one that tells you when a byte went wrong and still lets the board print its logs on the same wire. That is the frame format I wrote for the cameras, frame format v1, specified in `x/devices/camera/frame/doc.go`.

<div><a href="chunks.svg"><img src="chunks.svg" width="640" height="740" loading="lazy" title="Diagram: the stream and a chunk header." alt="Diagram of one image on the wire: free text, then the chunks of the image, then an optional detection record, then free text again; below it the 24 byte chunk header with magic ERIM, frame sequence, chunk index and count, payload length, flags, capture time and a CRC-32"></a></div>

An image is a run of chunks of up to 4,096 bytes, each with a 24-byte header: a magic number, the image's sequence number, the chunk's place in it, its length, flags, the capture time and a CRC-32. The first chunk starts with a 16-byte description of the image: width, height, pixel format, stride and the sensor. A 320 by 240 RGB565 image is 38 chunks. Between chunks, anything goes: boot banners and log lines are legal, and they reach the receiver as text. A receiver finds a chunk by its magic, checks the CRC, and on a mismatch drops the image and looks for the next magic one byte further on. An image that arrives with a chunk missing is counted as dropped and never drawn.

The format also has chunk resend messages, which the camera stream does not use: a bad chunk drops the image. At 115200 baud I lost no byte in a minute, and at that rate the wire is the slow part: one image takes 13.434 seconds to write, because the firmware polls the UART. Faster rates gave me contradictory results, so the stream runs at 115200.

The sender is small: `Send` of the `Writer` in `x/devices/camera/stream/writer.go` writes the image and then a record of what the detector found.

The detection record follows the image's last chunk: the image's size and the stage times, then 12 bytes per detection (class, score, box corners), then a CRC. A receiver that does not know records sees them as text, so an old decoder still gets the image.

After the record come log lines: the time of each stage, one line per detection, and three FNV hashes, of the detector's input and of its two outputs. I use them below.

## A page that is one file

The viewer is `web/index.html` next to the example: one file, JavaScript and CSS inline. It makes no network request and loads no external script. It has two inputs. "Connect board" opens the board's serial port with Web Serial at 115200. "Open replay" reads a capture file. The parser finds chunks and records by their magic, checks every CRC, assembles the image, and draws the boxes with class names, scores and the stage times. A frame with a bad chunk is listed as dropped and never drawn with another frame's boxes.

![The viewer page: the camera picture with the chair 55.1% box on the left; on the right the frame's detection, the stage times from a test build that also sends the picture over a faster serial port (detect 80.6 ms); the stream on main sends only the boxes, the link counters, the frame list and the device log.](unitv-viewer-page-1008.jpg "The viewer page replaying the same capture: the picture and its box, the stage times from a test build that also sends the picture over a faster serial port (detect 80.6 ms); the stream on main sends only the boxes, the link counters, the frame list and the device log.")

> Preview note, removed before publishing: image comes from the live stream: the frame list with one frame marked dropped. Slot 3.

## Does the board compute what the host computes?

A neural network on a small chip can quietly compute different numbers from a laptop, and a picture with boxes on it would not show it. So the firmware prints the three hashes after every frame, and I compare them with a host run of the same detector, a YOLOX nano model. For still images they are the same on the board and on the host, and so are the two detections, a laptop at 0.5680 and a tv at 0.4970. For camera frames the board's three hashes equal a host run on the same captured frame (in that last build).

The other detector, SSD-MobileNet on the K210's KPU, runs a frame of a test picture in 85.8 ms and matches the host's detection to four decimals, but not bit for bit; [the K210 networks post](/blog/k210-neural-networks-tinygo/) has the numbers and the compiler behind it.

## Where it stands

The YOLOX camera stream was a stream for stills, not video: in the last build that ran, one frame took 38.8 seconds, of which the detection was 25 seconds and the send 13.4. The code on main no longer starts it, because it runs out of memory while loading the model, and I have not fixed that yet.

The SSD detector is the other way round: it is wired to the camera, and it sends boxes but no picture. Built in its camera mode, the program captures the sensor's scaled 256 by 256 output, runs the detector and writes, for every frame, a short detection record: the frame number, the boxes, scores and class ids, and the stage times. Capture, prepare and detect take 89.3 ms a frame, and with the serial writes a frame comes about every 92 ms, 10.9 a second. The camera captures the next frame while the detector works on the last one, so the frame the detector sees is 100 to 200 ms old. I decoded its records from the board with my scanner, with no CRC failure and no gap in the numbering. The page reads those records too: it draws each one's boxes and class names on a plain 256 by 256 background, with the stage times, and marks it "boxes only".

A record is empty when nothing scores above the threshold, 0.5 by default. A mode with the threshold lowered to 0.25 exists for scenes where the model is unsure. The [camera mode of the SSD example](https://github.com/itohio/EasyRobot/tree/6ee4483fd931f3312849d54a72eb109a9562e6d0/drivers/unitv/examples/ssd) is on main.

## Try it

Two things run from the repository with no board. The first writes the replay file the page can open, a synthetic 160 by 120 scene of three frames with made-up detections, where the middle frame has a corrupted chunk. The second runs the protocol's golden vectors, byte sequences the format must produce and parse:

```sh
git clone \
https://github.com/itohio/EasyRobot
cd EasyRobot
git checkout \
6ee4483fd931f3312849d54a72eb109a9562e6d0
go run \
  ./drivers/unitv/examples/yolo/replay
go test ./x/devices/camera/frame \
  -run Golden
```

The first command rewrites `drivers/unitv/examples/yolo/web/replay.bin`, and a test checks the committed file equals what the generator writes. Then open `drivers/unitv/examples/yolo/web/index.html` in Chrome or Edge, press "Open replay" and pick `replay.bin`. You should see three frames listed: a car at 0.91 and a chair at 0.42 on one of them, and one listed as dropped. The golden test passes.

## What is next

The SSD stream sends boxes and no image; the next step is to send the frame too. Next to it is the other half of the K210 story, the neural-network kernels and the YOLO model that run on its KPU.
