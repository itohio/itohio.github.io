---
title: "TinyGo on RP2040 and ESP32"
date: 2026-12-25T18:10:00+02:00
draft: false
slug: tinygo-on-rp2040-and-esp32
description: "Every TinyGo post on this site in one place: audio and DMA on the RP2040, cameras on the ESP32-S3 and K210, small-screen UIs, e-paper and the DNDM wire."
author: admin
categories:
 - Technology
 - Hardware
tags:
 - TinyGo
---

TinyGo compiles Go for small chips. These are the posts on this site that use it, grouped by what they build. Each entry links to the full post.

## Audio and DMA on the RP2040

- [I2S in with TinyGo: reading a PCM1802 on an RP2040](/blog/i2s-in-tinygo-rp2040-pcm1802/): PIO makes the clocks, DMA moves the words, and drawn waveforms show the left-justified frame.
- [I2S out with TinyGo: a PCM5102A on an RP2040](/blog/i2s-out-tinygo-rp2040-pcm5102a/): one PIO state machine makes the clocks and data, DMA feeds it, and a waveform shows the frame.
- [DMA in TinyGo: theory, RP2040, ESP32 and the lofi pedal](/blog/dma-tinygo-rp2040/): how DMA works, then DMA in TinyGo on the RP2040 and on the ESP32 family, with animations and the pitfalls.
- [Lofi noise pedal in TinyGo: vinyl noise on an RP2040](/blog/lofi-noise-pedal/): vinyl hiss, dust, pops and scratches added to any line-level signal on an RP2040, with I2S by PIO and DMA on two cores.

## Cameras

- [An ESP32-S3 camera in TinyGo: OV3660, PSRAM, USB frames](/blog/esp32-s3-camera-tinygo/): a camera driver, an 8 MB PSRAM driver and a USB webcam for the XIAO ESP32-S3 Sense, in TinyGo with no ESP-IDF.
- [A K210 camera in TinyGo: capture, serial frames, a web page](/blog/unitv-k210-camera-tinygo/): getting a picture out of an M5Stack UnitV (K210, OV2640), sending it over a CRC-checked serial protocol and drawing it in one HTML file.

## Screens and UI

- [A Tufty 2040 badge UI in TinyGo with tinygui](/blog/tinygui-tufty-badge/): a 320x240 UI with up to 16 pages, live demos and a light scope, drawn in eight bands.
- [tinygui demos: a small screen in a few lines of TinyGo](/blog/tinygui-small-screen-demos/): a hello screen in 20 lines, a fire effect on an LED-matrix grid and a waterer app, with what a small TinyGo UI costs in lines, flash and allocations.
- [How e-paper works, and how I drive it from TinyGo](/blog/crowpanel-epaper-tinygo/): how e-paper particles, waveforms and greys work, and how TinyGo drives a CrowPanel 4.2 inch with fast refresh and four greys.

## Talking between devices

- [DNDM wire: one .proto, typed packets, small devices](/blog/dndm-wire-small-devices/): how one .proto gives host and TinyGo device the same typed packets, one frame byte by byte, and what it costs on an RP2040.
