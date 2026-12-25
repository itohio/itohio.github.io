---
title: "How e-paper works, and how I drive it from TinyGo"
date: 2026-12-23T10:05:00+02:00
draft: false
slug: crowpanel-epaper-tinygo
description: "How e-paper particles, waveforms and greys work, why the screen needs cleaning, and how TinyGo drives a CrowPanel 4.2 inch with fast refresh and four greys."
thumbnail: "thumbnail.png"
codeMaxLines: 20
author: admin
categories:
 - Technology
 - Hardware
tags:
 - TinyGo
 - ESP32-S3
 - E-paper
 - Display
 - CrowPanel
 - UC8179
 - EasyRobot
---

*Part 1 of 3 · [Part 2: cleaning, the fast refresh and the code →](/blog/crowpanel-epaper-tinygo-part-2/)*


A full refresh of my e-paper panel keeps the BUSY line low for about 1.15 seconds and drives every pixel through black and white on the way to the picture. A short step update on the same panel keeps it low for about a tenth of a second, and it can leave faint traces of whatever was there before. I wanted to know why those two behave so differently, then to make the fast one fast enough to be useful, and the slow one give me four greys instead of two. This post is how I got there, and the TinyGo code that does it.

The panel is a CrowPanel 4.2 inch e-paper, 400 by 300 pixels, **black and white**, on an ESP32-S3-WROOM-1-N8R8 module, with a UC8179 controller. A word on names first. The code calls the grey mode "four-colour", but the panel has no colour: those are four grey levels, made from two bits a pixel, and I call them grey levels from here on.

The code is in [EasyRobot](https://github.com/itohio/EasyRobot) ([the tree](https://github.com/itohio/EasyRobot/tree/83bb5b27f17eaa4dcec161525473b37a3385a903)): the device is `x/devices/epd/uc8179` and the firmware is `drivers/panel`.

The four-grey path is also in the panel firmware [on main](https://github.com/itohio/EasyRobot/tree/18a923ae). The `uc8179` code below is that path in the device package, with the same drive values.

## How an e-paper pixel works

An E Ink film is millions of microcapsules, each about as wide as a human hair. Each holds white and black particles in a clear fluid, and the two kinds carry opposite charge ([E Ink, how it works](https://www.eink.com/tech/detail/How_it_works)). A field of one sign pulls one colour of particle to the top, where the viewer sees it, and the opposite sign pulls the other. I leave the signs out on purpose: the sources I read disagree on which pigment is positive. What matters is that the two kinds move in opposite directions.

Under the capsules sits a back electrode for every pixel, and over them a transparent front electrode. The first paper on this, Comiskey and colleagues in [Nature, 1998](https://www.nature.com/articles/28349), drew exactly that: a layer of capsules between a transparent top electrode and a bottom one. Today E Ink also makes a version with microcups, open cups of fluid sealed on top, so I do not know which one my glass has. On my board the pixels are addressed by an active-matrix back plane and the controller's source and gate drivers.

<div><a href="epaper-cell.svg"><img src="epaper-cell.svg" width="1100" height="600" loading="lazy" title="Animation: one capsule, driven all the way, left alone, and stopped half way. Tap for full size." alt="Animation of one e-paper microcapsule with black and white particles and a viewer on top. Voltage one way brings the white ones up and they stay with no voltage. Switched off half way the other way, the particles hang in the fluid and the pixel is grey. More voltage brings the black ones up."></a></div>

Three things in that picture matter for everything that follows.

**The image stays with no power.** The 1998 paper saw an image stored for several months with no field at all, and called persistent display with zero power consumption the point of electronic paper. Holding the picture needs no power.

**The particles are slow.** They move through a viscous fluid, so drag balances the electric force and they creep at a steady speed. The 1998 paper shows the trade that decides most of this post: drive the capsule for a shorter time, or at a higher frequency, and the particles do not finish the trip and the contrast drops.

**A stop part way is a grey.** Switch the voltage off half way and the particles stay where they stopped, hanging in the fluid between the electrodes, and the pixel is grey. Only white and black end with the particles at the electrodes.

## Waveforms and the look-up table

A drive waveform is the sequence of voltages that takes a pixel to a grey level. A classic one has four stages: erase the old image, reset to black, clear to white, and write the new image. The middle two exist to wake the particles up, and give an accurate reference at the end of the third ([Wang and colleagues, Frontiers in Physics, 2021](https://www.frontiersin.org/journals/physics/articles/10.3389/fphy.2021.723106/full)). A Philips patent describes the same thing in other words: shaking pulses, a reset pulse that drives the pixel to a rail, then a driving pulse whose length sets the final grey ([US 7,623,113](https://patents.google.com/patent/US7623113B2/en)).

A controller does not work these out on the fly. It holds them as tables, and picks one per pixel by the transition, old colour to new colour. That is why my driver sends two planes: on the UC8179, in black-and-white mode, the old image goes to command `0x10` and the new one to `0x13`, and the pair of bits of each pixel selects one of four tables, white to white, black to white, white to black and black to black ([UC8179 datasheet](https://cursedhardware.github.io/epd-driver-ic/UC8179c.pdf), pages 17 and 19 to 22). There is also a table for the common electrode and one for the border.

A table is a short list of steps: a voltage level, a number of frames, and a repeat.

Here is a real one, the vendor's full-refresh table for a pixel that ends white, as my code carries it: `0x01, 0x54, 0x0A, 0x94, 0x00, 0x01`. On my board the top two bits of each phase byte are the level and the other six are the frame count, so `0x54` is 20 frames of drive one way, `0x0A` is 10 frames of none and `0x94` is 20 frames the other way. A pixel that ends black gets the same thing reversed. That layout is not the one the public datasheet describes; I worked it out from the board's timings, so it is inferred. The BUSY time grows by about 19.8 ms for every frame in a table, so wherever I need a frame time I quote 20 ms.

## How a grey is made

Grey is a position, not a colour. The Frontiers paper puts it plainly: a pixel shows different greys by adjusting the position of the particles. The 1998 paper's data shows the mechanism in one capsule: the longer you drive, the higher the contrast, until the particles have made a full trip and more time changes nothing. Stop earlier and the particles are only part of the way across, hanging in the fluid between the electrodes: that is a grey. In waveform terms, the length of the driving pulse sets the grey, and the reset before it brings the pixel to a known rail first. E Ink's list of waveform modes includes one with 16 greys and one with 4.

My four greys are exactly that. The driver plays 24 controller frames in all. A pixel that stays white gets no drive. The others drive toward black for a few frames and then hold: light grey for 1 frame, dark grey for 3, black for all 24. The four-grey refresh takes 634 ms in the demo. The ramp patches of the demo, read from a camera and normalised, come out at 1.000, 0.750, 0.344 and 0.000 for white, light, dark and black.

<div><a href="epaper-greys.svg"><img src="epaper-greys.svg" width="1100" height="690" loading="lazy" title="Animation: four greys from four drive lengths. Tap for full size." alt="Animation of four pixels, white, light grey, dark grey and black, each with a bar for its frames of drive out of 24: none, 1, 3 and 24. A short drive moves the black particles only part way up, so they hang in the fluid and the patch is grey; only 24 frames bring them to the top."></a></div>

In the cold the fluid thickens, so the same pulse moves the particles less far. My driver loads one set of tables for every temperature.

Part 2 covers why the screen needs cleaning, the fast refresh and the TinyGo code.

*Part 1 of 3 · [Part 2: cleaning, the fast refresh and the code →](/blog/crowpanel-epaper-tinygo-part-2/)*
