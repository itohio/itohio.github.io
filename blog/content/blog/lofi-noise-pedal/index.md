---
title: "Lofi noise pedal in TinyGo: vinyl noise on an RP2040"
date: 2026-12-17T17:19:14+02:00
draft: false
slug: lofi-noise-pedal
description: "A lofi noise pedal in TinyGo: vinyl hiss, dust, pops and scratches added to any line-level signal on an RP2040, with I2S by PIO and DMA on two cores."
thumbnail: "pedal-bench.jpg"
author: admin
categories:
 - Technology
 - Hardware
tags:
 - RP2040
 - TinyGo
 - Audio
 - DSP
 - I2S
 - Pedal
 - Lofi
---

*Part 1 of 4 · [Part 2: How the noise is made to The low-pass filter →](/blog/lofi-noise-pedal-part-2/)*


![The lofi noise pedal as a breadboard build, modules and jumper wires on a small perfboard: the OLED lit in the middle, the rotary encoder on the left, the converter boards below and a USB-C cable on the right](pedal-hero.jpg "The pedal as a breadboard build, not in an enclosure.")

## Why I built a lofi noise pedal

At a Christmas fair I bought a steel drum and a Plinky, and it inspired me to make music again, or at least to try. I had always wanted a Pocket Operator KO or something like it, for rhythms and short ideas on the go instead of doomscrolling, but I got a Koala sampler and it sat unused. I wanted to make ambient and lofi sounds, and I did not want to spend much time on a computer or phone editing and composing layers as before. So I wanted to use a Zoom H4n together with the Plinky and the Koala to build ambiences and effects for my drone and travel videos, and for the meditation videos I still plan to make and release. I built the pedal so that I can have the full pipeline without touching a computer, a DAW or Audacity, except maybe for mastering.

What I ended up with is a breadboard build, not in an enclosure yet, that takes a clean line-level signal from a Plinky, a Koala sampler or a Zoom H4n, and gives it back as if it were playing off an old record: **hiss**, **dust**, **pops with cracks** and **scratches**, each with its own settings. A small OLED screen and one rotary encoder set everything. One toggle switch bypasses the lot. The settings are still there after you unplug it.

![The breadboard build of the pedal from above: the RP2040-Zero, the rotary encoder, the lit OLED, and the PCM1802 and PCM5102A converter boards, wired with jumper wires](pedal-bench.jpg "The pedal on a breadboard.")

The firmware is [TinyGo](https://tinygo.org/) on a Waveshare RP2040-Zero. The audio and DSP code is in my [EasyRobot](https://github.com/itohio/EasyRobot) library, and the screens use my [tinygui](https://github.com/itohio/tinygui) library.

## What the lofi pedal does

You plug a line-level source into it: a synth, a sampler, a recorder. The pedal digitises it at 48 kHz and 24 bits, mixes in the noise, and plays it out through a DAC. The input is line level only. The ADC takes at most 3 V peak to peak, so a hotter source needs an attenuator in front. I did not design one.

- **Pops with cracks**: a low thump, with a sharp crack on top. One control slides from only thumps to only cracks.
- **Dust**: many soft, dull ticks, in stereo. One control makes them duller or brighter.
- **Scratch**: not synthesised. It plays short pieces of real recorded record scratches, once per turn of the record, at 33⅓, 45 or 78 rpm.
- **Hiss**: steady noise through a filter. You pick its tone, and tape or vinyl (vinyl adds a low rumble).
- **Warp**: a slow wave, like a record that is not quite flat, that makes the noise swell and dip. It moves the noise, not your signal.
- **Wow and flutter**: a slow and a fast wobble of the speed of your own signal, as when a tape deck or a record player does not hold its speed. They change the pitch, and a dip in the level can follow the same slow wave.
- **Low-pass filter** and **input gain**, for taking the top off the sound and for hot sources.

No two power-ups play the same noise: the generators are seeded from the chip's own random-number generator, the boot counter and the clock.

## The hardware: RP2040-Zero, PCM1802 and PCM5102A

The board is a Waveshare RP2040-Zero, powered over USB-C. The pins below are its GPIO numbers.

| Part | What it is, and its pins |
|---|---|
| Board | Waveshare RP2040-Zero |
| DAC | PCM5102A module<br>I2S: BCK GP10, LRCK GP11, DOUT GP12 |
| ADC | PCM1802 board<br>DIN GP13, MCLK GP14 |
| Display | SSD1306 128×64 OLED (0.96 inch), I2C<br>SDA GP4, SCL GP5 (I2C0) |
| Encoder | HW-040 rotary encoder with push switch<br>A GP6, B GP7, push GP8 |
| Bypass | latching toggle switch<br>GP15 |

<div>
<a href="wiring.png"><img src="wiring.png" width="1024" loading="lazy" title="Wiring of the full circuit. Tap for full size." alt="Wiring of the full circuit: RP2040-Zero, PCM5102A DAC, PCM1802 ADC, OLED, encoder and bypass toggle"></a>
</div>

Three things are easy to get wrong, all learned on the bench:

- **The PCM1802 needs 5 V** from the USB port. On 3.3 V alone it did not work and its data output read zero.
- **The PCM5102A has solder jumpers on the back** (filter, de-emphasis, format, soft-mute) and its SCK pin goes to ground, so that it makes its own clock from the bit clock.
- **The PCM1802 board sends left-justified data** unless its FMT0 pad is bridged high. The firmware reads left-justified and re-aligns the samples; a build option reads I2S if you bridge the pad.

## I2S on an RP2040: PIO, DMA and the master clock

The RP2040 has no I2S block. Its PIO (programmable I/O) makes the clocks and shifts the bits instead, and DMA moves the samples between the PIO and RAM. The board is the master: it generates bit clock BCK, word clock LRCK and a master clock MCLK, for both converters. With 64 bit-clock cycles per frame, MCLK at 256 times the sample rate is 12.288 MHz at exactly 48 kHz, and 12.3 MHz at the rate this board really makes (below). The PCM1802 needs it on GP14. The PCM5102A does not, because it makes its own from BCK.

<div>
<a href="signal-path.svg"><img src="signal-path.svg" width="1100" height="600" loading="lazy" title="The signal path. Tap for full size." alt="Signal path of the lofi pedal: line in, PCM1802 ADC, I2S in by PIO and DMA, the effects on core 1, I2S out by PIO and DMA, PCM5102A DAC, line out"></a>
</div>

The sample rate the board really makes is 48,046.875 Hz, 976 parts per million high (calculated), because the PIO clock divider is a whole number, 8, on the 196.8 MHz system clock, and no whole divider gives exactly 48,000 Hz.

I met the master clock before, on an ESP32, and it was not pleasant: [ESP32 as Bluetooth audio receiver](/acoustics/esp32-as-bluetooth-audio/) is the story of a CS4344 DAC that needed an MCLK the ESP32 module did not give cleanly. The ESP32 side of this work is now in EasyRobot too: [x/devices/esp32i2s](https://github.com/itohio/EasyRobot/tree/main/x/devices/esp32i2s). The RP2040 port the pedal uses is [x/devices/i2s](https://github.com/itohio/EasyRobot/tree/main/x/devices/i2s). It is full duplex: DMA channels ping-pong 64-frame blocks, in and out, and a block that comes late is dropped as a pair with its twin, and counted.

## Two cores, one rule each

The RP2040 has two cores, and the pedal gives each one a rule.

<div>
<a href="cores.svg"><img src="cores.svg" width="1100" height="640" loading="lazy" title="What each core does. Tap for full size." alt="The two cores of the lofi pedal: core 0 runs controls, screens, serial and flash saves; core 1 runs only audio; arrows show the settings hand-over, the flash-write sequence and the scope ring"></a>
</div>

**Core 1 does the audio and nothing else.** It is started from EasyRobot's [x/devices/core1](https://github.com/itohio/EasyRobot/tree/main/x/devices/core1) with the bootrom's own FIFO handshake, has its own stack, and runs no scheduler. Everything on it is integer maths on buffers that exist before the first sample, with the resonator banks and the random-distribution tables computed in advance. It never allocates. A script in the firmware's source, `check-allocs.sh`, walks the call graph of the audio function in the built firmware and fails on any path to the allocator, the garbage collector or soft-float.

**Core 0 does everything slow**: the screens, the encoder, USB serial and the flash. Settings cross from core 0 to core 1 as plain words, in a block with a sequence counter. The writer makes the counter odd while it writes and even when it is done. Core 1 copies the block between audio blocks and drops the copy if the counter moved while it copied, so it never plays a half-written setting.

**The audio never stops for a save.** Writing flash stalls any code that runs from flash, and the audio core does. So core 0 asks core 1 to park in a small routine that lives in RAM. The effects ramp out over one block, the I2S keeps streaming, and the routine passes the dry signal through for the few tens of milliseconds the write takes. Settings are written two seconds after the last change, so turning through a menu makes one write. They alternate between two flash sectors, so a power cut during a write leaves the last good record.

## How long a block takes

One block is 64 frames, and at 48 kHz that is 1.33 ms. Core 1 has to mix the effects into a finished block before the next one is whole.

<div>
<a href="block-timing.svg"><img src="block-timing.svg" width="1100" height="560" loading="lazy" title="One block on a timeline. Tap for full size." alt="One 64-frame block of the lofi pedal: the receive DMA fills a block while core 1 mixes the previous one and the transmit DMA sends the result; two measured load bars, 61.0 and 81.2 percent of a block"></a>
</div>

In the diagram, the two blue bars are measured, and 100 percent is one 1.33 ms period. I measured the load on the board with every effect on, the low-pass in its global position, dust at its loudest step, and warp on, in two runs of about two minutes. The audio core used a median of 61.0 and 58.3 percent of each block, and the worst block used 79.5 and 81.2 percent. Nothing was dropped, and neither run raised a health alarm. A separate run of 665 seconds had no resets and no underruns, and ten saves in a row raised no alarm.

Part 2 makes the noise and filters it.

*Part 1 of 4 · [Part 2: How the noise is made to The low-pass filter →](/blog/lofi-noise-pedal-part-2/)*
