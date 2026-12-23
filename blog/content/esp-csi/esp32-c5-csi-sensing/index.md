---
title: "ESP32-C5 CSI Sensing with LHCP and RHCP Antennas"
date: 2026-10-21
description: "Two ESP32-C5 boards with LHCP and RHCP antennas sense motion, presence and breathing from WiFi CSI. The direct path is too strong; joining a router freezes CSI."
draft: false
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
  - lhcp
  - rhcp
  - antennas
keywords: ["ESP32-C5 CSI", "WiFi CSI presence detection", "WiFi breathing detection", "LHCP RHCP antenna isolation", "ESP32 channel state information"]
---

I finally had some free time to try WiFi sensing myself, with a few tweaks. Two problems stand out: the direct signal between the antennas is too strong, and the channel state information (CSI) the boards sense with freezes when a board joins a home router. The first is open. The second has a trigger, the router join, and the sensing build avoids it by running its own access point.

The code is a prototype: [xpol-csi](https://github.com/itohio/xpol-csi/tree/86cbc1ddaa37cdd97ed3e778867ec442a47e1e52) on GitHub, ESP-IDF C++ built with PlatformIO, for two Seeed Studio XIAO ESP32-C5 boards with one left-hand (LHCP) and one right-hand (RHCP) circularly polarized antenna.

## The setup

The two boards are soldered side by side. They share UART and power, so they can talk to each other.

- The boards decide on their own which one is the **leader** and which is the **follower**.
- The leader hosts a web app over its own WiFi access point.
- Both boards illuminate the room with ESP-NOW broadcast frames at 100 Hz, on one channel the leader picks at boot, and each senses the other's frames.
- The follower reports its features to the leader over UART. The filtering that finds motion, human presence and breathing runs on the boards, and the [DSP section](https://github.com/itohio/xpol-csi/blob/86cbc1ddaa37cdd97ed3e778867ec442a47e1e52/README.md#dsp) of the README describes it.

I wanted to be able to switch WiFi channels, but then the access point would not work.

The firmware is ESP-IDF. I opted out of updating TinyGo for this, since that needed too much effort for a one-night experiment.

> Preview note, removed before publishing: photo slot 1 of 6. The proof of concept: both C5 boards soldered side by side, with the UART and power wires visible.

## LHCP on one side, RHCP on the other

Motion is predominantly a reflection. The idea is to put the LHCP antenna on one board and the RHCP antenna on the other, so the polarization acts as a rough filter on reflections.

My working assumption is that a reflection flips the handedness, so the opposite-handed antenna should prefer reflected energy over the direct path.

> Preview note, removed before publishing: photo slot 2 of 6. The two antennas, one LHCP and one RHCP, in place on the boards.

## The direct path problem

The direct signal between the two antennas is far too strong. What I know is wrong with the geometry:

- The antennas are close together, so the separation is a near-field one.
- The shield between them is smaller than the minimum it should be, and it sits at a non-ideal distance.
- A metal shelf is right next to the antennas.
- The antennas are poorly aligned.

For the shield, I had fume extractor filter foam lying around. It measures about 600 kΩ over 5 mm, so I figured it would be better than nothing as a makeshift RF absorber. It did not fix the direct signal. Whether the foam absorbs anything at WiFi frequencies is unknown. Finding out takes two directional or horn antennas, which I do not have, though I might build one, and an anechoic chamber, which I do not have either. So the foam is a guess.

> Preview note, removed before publishing: photo slot 3 of 6. The separator with the foam absorber between the two antennas.

I tried moving the antennas around and reached **26 dB** of separation. Then the glue settled, and the separation went back to about **4 to 8 dB**. The separation figures are RSSI.

## What the sensing looks like

The leader's web app shows the data in real time: the breathing trace, the spectrograms and the CSI subcarriers.

> Preview note, removed before publishing: photo slot 4 of 6. A screenshot of the web app showing the breathing trace.

> Preview note, removed before publishing: photo slot 5 of 6. A screenshot of a spectrogram.

> Preview note, removed before publishing: photo slot 6 of 6. A screenshot of the CSI traces, the subcarrier plot.

I got the breathing plot when the separation was high. The spectrograms, however, show noise, so the breathing trace might be just noise too.

## The router freeze

Hosting an access point and streaming binary frames to the web app, with real-time sensing data and the channel subcarriers, works at the same time. That part is fine.

Joining a router is what breaks CSI. A board whose WiFi station (the client side) is associated to the home router gets a frozen CSI buffer within 40 to 120 seconds of power-on, with or without its own access point. The follower never joins a network and never froze.

The details of the freeze:

- CSI keeps reporting valid frames, but all the values are identical. The packets are byte-for-byte the same.
- It survives soft resets and resets.
- It goes away only after a power cut. Both USB cables come out, because the boards' 5 V rails are joined.

So the firmware has one network mode per build. The `step4_*` build runs the access point and is the one for sensing. The `debug_*` build joins the router and gives a frozen leader receiver, so it is not for sensing.

## Where things stand

The boards run filters for presence, motion and breathing. A person moving near them is detected, and no sleep session showed a breathing line. Whether the breathing is real is open, because the spectrograms show noise. The direct path between the antennas is too strong, and the glue showed how fragile 26 dB was. The router freeze has its trigger, and the sensing build runs without it. The repo's [STATE.md](https://github.com/itohio/xpol-csi/blob/86cbc1ddaa37cdd97ed3e778867ec442a47e1e52/STATE.md) holds the experiment's current state.

These are the first steps into something more interesting. Some of the next CSI experiments have a lot to do with FPV.
