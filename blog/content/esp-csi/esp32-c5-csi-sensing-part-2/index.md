---
title: "Life Signs Detected: Breathing from ESP32 WiFi CSI, part 2: CSI in C++ on ESP-IDF"
date: 2026-12-25T18:40:00+02:00
description: "My ESP-IDF C++ code for two ESP32-C5 boards, the TinyGo path for CSI, a two-antenna idea for breathing, and where things stand."
draft: false
seoTitle: "ESP32-C5 CSI Code, TinyGo and Two Antennas"
images: ["og.png"]
toc: true
categories:
  - Hardware
  - WiFi Sensing
tags:
  - esp32-c5
  - csi
  - wifi-sensing
  - presence-detection
  - breathing-detection
  - tinygo
  - lhcp
  - rhcp
keywords: ["ESP32 CSI", "WiFi CSI breathing detection", "ESP32-C5 CSI", "WiFi sensing TinyGo", "life signs detection with WiFi"]
---

*[← Part 1](/esp-csi/esp32-c5-csi-sensing/) · Part 2 of 2*

This is part 2 of the ESP32 CSI breathing post. [Part 1](/esp-csi/esp32-c5-csi-sensing/) covers why radio can show life signs and how CSI works on the ESP32.

## CSI in C++ on ESP-IDF

My code is [xpol-csi](https://github.com/itohio/xpol-csi/tree/86cbc1ddaa37cdd97ed3e778867ec442a47e1e52): ESP-IDF C++ built with PlatformIO, for two Seeed Studio XIAO ESP32-C5 boards.

Both boards illuminate the room with ESP-NOW (Espressif's connectionless protocol) broadcast frames at 100 Hz, on one channel the leader picks at boot, and each senses the other's frames. The CSI path is five calls: [turn on promiscuous mode, register the promiscuous callback, set the CSI config, register the CSI callback and enable CSI](https://github.com/itohio/xpol-csi/blob/86cbc1ddaa37cdd97ed3e778867ec442a47e1e52/src/radio.cpp#L408-L413). Promiscuous mode means the radio passes up every frame it hears, not only those addressed to the board. The [callback](https://github.com/itohio/xpol-csi/blob/86cbc1ddaa37cdd97ed3e778867ec442a47e1e52/src/radio.cpp#L169-L211) runs in the WiFi task, so it only drops bad frames and copies the subcarriers into a ring buffer. A consumer task reads the ring, keeps the amplitude of 16 selected subcarriers and runs the filters. The [DSP section](https://github.com/itohio/xpol-csi/blob/86cbc1ddaa37cdd97ed3e778867ec442a47e1e52/README.md#dsp) of the README describes them: a motion detector and a breathing detector that look for a line in the breathing band.

The boards decide on their own which one is the leader and which is the follower. The leader hosts a web app over its own access point and shows the data in real time: the breathing trace, the spectrograms and the CSI subcarriers.

One thing in this code needs care. A board whose WiFi station (the client side) is associated to a home router gets a frozen CSI buffer within 40 to 120 seconds of power-on: valid frames, byte-for-byte identical values, and only a power cut clears it. So the firmware has one network mode per build: `step4_*` runs its own access point and is the one for sensing, and `debug_*` joins the router and is not.

## From C++ to TinyGo

TinyGo is Go for tiny spaces, and that is where I want this code. TinyGo's WiFi package for the ESP chips is [espradio](https://github.com/tinygo-org/espradio). It has no CSI API, but the CSI code is already there: Espressif's precompiled WiFi libraries (blobs), which espradio links for the ESP32, C3, S3, C5 and C6, contain `esp_wifi_set_csi` and its friends. Espradio's init sets [`csi_enable = 0`](https://github.com/tinygo-org/espradio/blob/d9a7d2abc8b0c3caf0ec5b455ef05917c052fcfc/radio.c#L238), and nothing in espradio registers a CSI callback.

What is missing is glue, and it is small: switch CSI on at init, pass a config, and copy each callback's subcarriers into a ring buffer that Go can read. Rust's [esp-radio](https://github.com/esp-rs/esp-hal/blob/main/esp-radio/src/wifi/csi.rs) did the same on the same blobs. The C5 is the other half: TinyGo's development branch has a [XIAO ESP32-C5 target](https://github.com/tinygo-org/tinygo/blob/dev/targets/xiao-esp32c5.json), and espradio builds WiFi for it.

I am experimenting with that glue, and the aim is to merge it into espradio upstream, so that "CSI in TinyGo" is a package anyone can import. The C++ firmware stays the reference for what the Go version has to match.

## The two-antenna idea

Motion is predominantly a reflection, and the direct signal between the two boards is the thing that spoils the measurement. So the idea: put an antenna null (the direction where an antenna radiates almost nothing) in the null of another antenna, and use opposing polarizations, a left-hand circularly polarized antenna (LHCP) on one board and a right-hand one (RHCP) on the other. My assumption is that a reflection flips the handedness, so the opposite-handed antenna should prefer reflected energy over the direct path. The two boards are soldered side by side and share UART and power.

It slightly flopped. Even with the nulls aligned and the polarizations opposed, the immediate reflection off the environment still overwhelms the analog-to-digital converter (ADC) on the second board.

The numbers are in the [experiment notes](https://github.com/itohio/xpol-csi/blob/86cbc1ddaa37cdd97ed3e778867ec442a47e1e52/STATE.md). The first antenna, after I aligned it by flexing its box, [put 31 to 35 dB between the boards](https://github.com/itohio/xpol-csi/blob/86cbc1ddaa37cdd97ed3e778867ec442a47e1e52/STATE.md#L92), and I could see myself move in the CSI traces. The reworked antenna [gives 20 to 22 dB](https://github.com/itohio/xpol-csi/blob/86cbc1ddaa37cdd97ed3e778867ec442a47e1e52/STATE.md#L93), logged at both 2 and 14 dBm of transmit power. At 14 dBm, which is where [the firmware sets the boards](https://github.com/itohio/xpol-csi/blob/86cbc1ddaa37cdd97ed3e778867ec442a47e1e52/src/config.h#L42), the receivers [saw -8 and -6 dBm](https://github.com/itohio/xpol-csi/blob/86cbc1ddaa37cdd97ed3e778867ec442a47e1e52/STATE.md#L67-L69) with their gain at the lowest step, which is the 14 dBm minus the 22 and 20 dB. The CSI comes out as 8-bit numbers with a mean amplitude of 27.5 and a frame-to-frame fluctuation of 0.7, about 32 dB below the mean ($20\log_{10}(27.5/0.7) \approx 32$). A breathing reflection has to stand out of that.

<div><a href="two-antenna.svg"><img src="two-antenna.svg" width="620" height="420" loading="lazy" title="Diagram: opposite-handed antennas with their nulls aligned and an absorber between them. The reflection off the room still reaches the second board. Tap for full size." alt="Diagram of two boards side by side. The left antenna is left-hand circularly polarized, the right one right-hand, with their nulls aligned along a dotted line between them and a hatched absorber in the gap. An orange line goes from the left antenna up to a wall and down to the right antenna: the reflection off the room still reaches the second board's converter."></a></div>

I did get a rather good signal-to-noise ratio by moving the antennas by hand. Moving them puts an absorber into the immediate path, or slightly detunes the antennas. Their tuning is the open question, and my tinySA spectrum analyser can show it. I wanted a proof of concept in one or two evenings, and it slightly worked.

![A white rod with a printed antenna wrapped round its end, a foam block above it and the antenna cable running off to the right](c5-antenna.jpg "One of the antennas, on its white rod, with its cable.")

![Two printed antennas on one white rod, one above and one below a pair of black foam slabs that sit between them](c5-absorber.jpg "The two antennas with the foam absorber between them.")

## Where things stand

The boards run filters for presence, motion and breathing, and a person moving near them is detected. No sleep session showed a breathing line, and what looks like breathing in the spectrograms can be noise. The two-antenna idea is the open part, and the router freeze has its trigger. The core is CSI and getting it into TinyGo, and it started as a fascination with Star Trek and its life signs.

Some of the next CSI experiments have a lot to do with FPV.

That is where the CSI work stands.

*[← Part 1](/esp-csi/esp32-c5-csi-sensing/) · Part 2 of 2*
