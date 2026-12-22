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

I will also say where it stops. The YOLOX detector that was meant to draw boxes on those pictures does not boot from the current main of my repository, and its stream is slow. The faster SSD detector now sends boxes for every camera frame, but still no image. All of it is below, with numbers.

<div><a href="path.svg"><img src="path.svg" width="640" height="700" loading="lazy" title="Diagram: from sensor to page. Tap for full size." alt="Diagram of five stages from top to bottom: the OV2640 sensor gives a 320 by 240 RGB565 image of 153,600 bytes, the K210 DVP captures it in 57.3 milliseconds, the frame encoder cuts it into 38 chunks, the serial port at 115200 baud takes 13.4 seconds for an image, and one HTML file checks every chunk and draws the image"></a></div>

*Diagram: the path of one image. The two times are measured on my board. Tap for full size.*

> Preview note, removed before publishing: image comes from the live stream: a frame the board captured, drawn by the page, at full size. Slot 1.

## The board and its camera

The board is an M5Stack UnitV: a K210 with an OV2640 sensor. The sensor answers on the camera bus at address 0x30, product id 0x26, version 0x42, which is how I know I am talking to an OV2640 and not to something else. TinyGo can target the K210, and the camera code is a small device in EasyRobot, in `x/devices/camera`, with a K210 backend that drives the chip's DVP, the digital video port.

## A picture of zeros

The DVP wrote only zero bytes. The sensor was configured, the capture finished, and every byte in the buffer was 0. The reason was one bit. The DVP's eight data inputs are the same pins as the chip's first SPI port, and a system-control bit routes them to the DVP. Until that bit was set, the DVP read nothing. This is the line that fixes it, from `x/devices/camera/k210dvp/dvp_k210.go`, lines 76 to 79:

```go
	// The DVP's eight data inputs are the SPI0 D0–D7 pins; this routes them
	// to the DVP (SDK sysctl_set_spi0_dvp_data). Without it every pixel
	// reads 0 (observed on the UnitV).
	kendryte.SYSCTL.MISC.SetBits(kendryte.SYSCTL_MISC_SPI_DVP_DATA_ENABLE)
```

With the bit set, I made the sensor produce colour bars and checked what came out. The bars arrived in the right order: white, yellow, cyan, green, magenta, red, blue, black. My first check failed, because it demanded flat colour across a whole bar and the edges between bars blend. The second check left the edges out, and the interiors stayed within three levels of each other.

## Capturing a frame

The camera API is two calls. `camera.Open` identifies the sensor and sets up the capture path, and `Capture(buf)` fills a buffer you own and returns a frame that points into it. The frame is valid until the next `Capture`, and capture does not allocate. The first frame after `Open` is taken before the exposure has settled and comes out saturated, so a program should throw some frames away. The example firmware throws away ten.

This is the part of the example's camera loop that matters here, `drivers/unitv/examples/yolo/main.go`. The detector's part is cut, and so is the setup between the two pieces:

```go
	cfg := camera.Config{Mode: sensor.Mode{Resolution: sensor.QVGA, Format: sensor.RGB565}}
	cam, err := k210dvp.Open(cfg, unitv.CameraPins)
	if err != nil {
		return err
	}
	// …
	for range 10 { // let auto exposure settle
		cam.Capture(buf)
	}
	start := time.Now()
	var sendPrev time.Duration
	for {
		t0 := time.Now()
		fr, err := cam.Capture(buf)
		if err != nil {
			println("yolo: capture:", err.Error())
			continue
		}
		t1 := time.Now()
		// …
		if err := s.send(fr.Data, us(t0.Sub(start)), dets, det.Labels(), times, fnv); err != nil {
			println("yolo: send:", err.Error())
		}
		sendPrev = time.Since(t2)
	}
```

I use QVGA, 320 by 240, in RGB565, little-endian: 153,600 bytes a frame. That is what the detector wants, and it is also what the page shows, so the picture is what the detector saw. On my board a capture takes 57.3 ms, which is 15.2 frames a second. I measured 100 frames per setting. The sensor's own scaled planar output is faster, 32.8 ms, the sensor's frame period, but it is not the format I send.

## A serial wire that survives noise

A 154 KB frame has to leave through a UART. I wanted a format a receiver can pick up in the middle of a stream, one that tells you when a byte went wrong and still lets the board print its logs on the same wire. That is the frame format I wrote for the cameras, frame format v1. The whole specification is the package comment of `x/devices/camera/frame/doc.go`, and its heart is the chunk header, lines 12 to 23:

```go
//	Chunk = Header (24 B) || Payload (payload_len B, no padding)
//
//	Header:
//	 off size field
//	  0  u32  magic       0x4D495245, bytes on the wire "ERIM"
//	  4  u32  frame_seq   +1 per image; wraps
//	  8  u16  chunk_idx   0 .. chunk_cnt-1
//	 10  u16  chunk_cnt   ≥ 1
//	 12  u16  payload_len 1 .. 4096
//	 14  u16  flags       bit0 first, bit1 last, bit2 image meta present
//	 16  u32  frame_ts    device clock, µs, low 32 bits (capture start)
//	 20  u32  crc32       CRC-32/IEEE over header bytes 0..19, then the payload
```

<div><a href="chunks.svg"><img src="chunks.svg" width="640" height="740" loading="lazy" title="Diagram: one image on the wire, and its chunk header. Tap for full size." alt="Diagram of one image on the wire: free text, then the chunks of the image, then an optional detection record, then free text again; below it the 24 byte chunk header with magic ERIM, frame sequence, chunk index and count, payload length, flags, capture time and a CRC-32"></a></div>

*Diagram: the stream and a chunk header. Drawn from the specification. Tap for full size.*

An image is a run of chunks of up to 4,096 bytes, and the first chunk starts with a 16-byte description of the image: width, height, pixel format, stride and the sensor. A 320 by 240 RGB565 image is 38 chunks and 154,528 bytes on the wire. Between chunks, anything goes: boot banners and log lines are legal, and they reach the receiver as text. A receiver finds a chunk by its magic, checks the CRC, and on a mismatch drops the image and looks for the next magic one byte further on. An image that arrives with a chunk missing is counted as dropped and never drawn.

The format also has chunk resend messages. The camera stream in the example does not use them, so there is none: at 115200 baud I measured no lost byte in 60 seconds, and the image is simply dropped if a chunk is bad. At that rate the wire is the slow part. One image takes 13.434 seconds to write, because the firmware polls the UART. I tried faster rates and got contradictory results: one test lost bytes at 1.5 Mbaud, a later one saw 1.5 Mbaud arrive clean and several higher rates not arrive at all, and I have not settled why. So 115200 is the rate I trust, and I claim nothing about the ceiling.

The sender is small. This is `send` from `drivers/unitv/examples/yolo/stream.go`, lines 35 to 44: it writes the image and then, if there is a detector, a record of what it found.

```go
func (s *streamer) send(img []byte, ts uint32, dets []frame.Detection, labels []string, t frame.StageTimes, fnv [3]uint32) error {
	n := copy(s.dets[:], dets)
	s.rec = frame.Detections{Seq: s.enc.Seq(), Width: s.meta.Width, Height: s.meta.Height, Times: t, Dets: s.dets[:n]}
	if err := s.enc.WriteImage(s.meta, ts, img); err != nil {
		return err
	}
	s.buf = frame.AppendDetections(s.buf[:0], &s.rec)
	if _, err := s.w.Write(s.buf); err != nil {
		return err
	}
```

The detection record follows the image's last chunk: a header with the image's size and the stage times, then 12 bytes per detection (class, score, box corners), then a CRC. With no detection it is 36 bytes. A receiver that does not know records sees them as text, so an old decoder still gets the image. The tests for this were checked against ten deliberately broken variants of the code, and caught all ten.

After the record come log lines: how long the frame took in each stage and one line per detection. The last of them carries three FNV hashes, of the detector's input and of its two outputs. Those hashes matter in a moment.

## A page that is one file

The viewer is `web/index.html` next to the example: 341 lines, one file, JavaScript and CSS inline. It makes no network request, nothing to fetch and no external script; I counted zero. It has two inputs. "Connect board" opens the board's serial port with Web Serial at 115200. "Open replay" reads a capture file. The parser finds chunks and records by their magic, checks every CRC, assembles the image, and draws the boxes with class names, scores and the stage times. A frame with a bad chunk is listed as dropped and never drawn with another frame's boxes. In a headless browser on a local file it parses and draws five images and five records in about 8 ms, so around 1.6 ms a frame.

> Preview note, removed before publishing: image comes from the live stream: the page with a board frame, its boxes, class names and stage times. Slot 2.

> Preview note, removed before publishing: image comes from the live stream: the frame list with one frame marked dropped. Slot 3.

I have to be careful about what I have run. The replay path I drove headless, including the dropped frame. The live "Connect board" path I have not yet driven myself with a real board in a browser. That is the reason the pictures in this post are marked as coming later.

## Does the board compute what the host computes?

The detector is a YOLOX nano model, and the check I care about is that the K210 and a host computer agree. The firmware prints the three hashes after every frame. For still images the hashes, `fnv_scores a8beb4f2` and `fnv_boxes caca354e`, and the two detections, a laptop at 0.5680 and a tv at 0.4970, are the same on the board and on the host, at two optimisation levels and with both collectors. For camera frames, the board's three hashes equalled a host run of the same detector on the same captured frame in every frame I compared: four of four in the first capture, four of four in a second, and three of three at a higher optimisation level.

Two things make that weaker than it sounds. The host side for the camera frames was a scratch tool of mine that is not in the repository. And most of those frames had no detection at all: of all of them, one had a box, a keyboard at 0.3774 on a dim desk, a false positive. So what I showed is that the input and both outputs hash the same, mostly on "nothing found". I have not recorded a correct box on a real object from the board yet.

The other detector I ran, SSD-MobileNet on the K210's KPU, is the opposite case. It runs a frame in 147.9 ms, 6.76 frames a second, and its detection equals the host's to four decimals: class 71, score 0.7656. But it is not bit for bit: the first segment, 24 KPU layers, matches on only 89.5 percent of its values, at most four steps off, and the first layer where the chip leaves my Go model of the KPU is a 1 by 1 convolution, off by one step on 11 of 393,216 values. I have not found why. The other nine KPU segments and every CPU layer are bit-equal when each is run on the board's own inputs.

## Where it stands

The YOLOX camera stream works, on an older build. On today's main it does not boot: the firmware prints `fatal error: out of memory` in setup, on every reset. Bisecting on the board found the first bad change; the build before it boots. My best guess is that a 24-byte growth of one struct pushed the loader past a limit on contiguous memory, but that is a guess, and a fix is coming. So I will not tell you to build the camera example from main and expect boxes. The board in front of me runs the last build that boots.

When it runs, it is slow. At that build one frame takes 38.8 seconds: the capture is under 70 ms, the letterbox 125 ms, the detection 25 seconds and the send 13.4 seconds. That is 0.026 frames a second. This is a stream for stills, not video.

The SSD detector is the other way round: it is wired to the camera now, and it sends boxes but no picture. Built in its camera mode, the program captures the sensor's scaled 256 by 256 output, runs the detector and writes, for every frame, a short detection record: the frame number, the boxes, scores and class ids, and the stage times. In one run on my board, 189 frames took 188.3 ms each to capture, prepare and detect, and with the serial writes a frame came every 197.05 ms, about five a second. In a separate log of the same program, ten resets in a row each booted and ran 26 or 27 frames with no fatal error. In a third run, at the lower threshold below, I decoded 337 records from the board with my scanner and found no CRC failure and no gap in the numbering. The page reads those records too: it draws each one's boxes and class names on a plain 256 by 256 background, with the stage times, and marks it "boxes only".

Three cautions. At the default score threshold of 0.5 nothing I pointed the camera at scored high enough to draw a box, so those records are empty. The 337 records came from a build with the threshold lowered to 0.25, and I have not checked their boxes against what was in front of the lens, so I do not call them right. And no person has yet watched the page draw them from a live board; I decoded the stream with a tool and drove the replay file in the page. The [camera mode of the SSD example](https://github.com/itohio/EasyRobot/tree/49713da63bc37c4864cd86c9986c6fc95a1d968c/drivers/unitv/examples/ssd) is on main, but the code in this post is pinned to the version in the try-it below.

## Try it

Two things run from the repository with no board. The first writes the replay file the page can open, a synthetic 160 by 120 scene of three frames with made-up detections, where the middle frame has a corrupted chunk. The second runs the protocol's golden vectors, byte sequences the format must produce and parse:

```sh
git clone \
https://github.com/itohio/EasyRobot
cd EasyRobot
git checkout \
dd28f15a850e32471ef7335ebb6c0cc0a37dac1f
go run \
  ./drivers/unitv/examples/yolo/replay
go test ./x/devices/camera/frame \
  -run Golden
```

The first command rewrites `drivers/unitv/examples/yolo/web/replay.bin`, and a test checks the committed file equals what the generator writes. Then open `drivers/unitv/examples/yolo/web/index.html` in Chrome or Edge, press "Open replay" and pick `replay.bin`. You should see three frames listed: a car at 0.91 and a chair at 0.42 on one of them, and one listed as dropped. I ran the two commands in a clean copy of that commit, and both pass.

## What is next

Real pictures. The SSD stream sends boxes and no image yet. When the stream carries the frame as well, and the YOLOX build boots from main again, this post gets the images that now sit under its preview notes: a frame from the board, drawn by the page, and the page with its boxes and stage times. Next to it is the other half of the K210 story, the neural-network kernels and the YOLO model that run on its KPU.
