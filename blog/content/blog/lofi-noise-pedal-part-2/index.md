---
title: "Lofi noise pedal in TinyGo, part 2: How the noise is made to The low-pass filter"
date: 2026-12-25T18:02:00+02:00
draft: false
slug: lofi-noise-pedal-part-2
description: "Real record noise is not one thing, so the pedal makes four, and each has its own random timing and its own random size."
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

*[← Part 1: Why I built a lofi noise pedal to How long a block takes](/blog/lofi-noise-pedal/) · Part 2 of 4 · [Part 3: Wow and flutter →](/blog/lofi-noise-pedal-part-3/)*

This is part 2 of the lofi pedal post; part 1 covers the pedal, its hardware, I2S and the block timing.

## How the noise is made

Real record noise is not one thing, so the pedal makes four, and each has its own random timing and its own random size.

### When: random arrival times

Pops, dust and scratches arrive at random times. The plain model for events that arrive independently is a **Poisson process**: you set the average rate, and the gaps between events are random. Real crackle is not that even, it comes in bunches. So there is a **Cluster** control: at zero you get plain Poisson timing; higher, and each event brings a few more after it, close together, while the average rate stays what you set.

### How hard: Weibull sizes

Each event also has a random strength, drawn from a **Weibull distribution**, the one reliability engineers use for how things fail. The control is called **Care**, as in how well the record was looked after. High Care gives events of about the same size. Low Care gives a wide mix, mostly small, a few loud.

### The four sounds

**Pops with cracks.** A pop is a step that rings through a damped resonator, which gives the thump. The crack is a different thing: a short burst of high-passed noise with a very fast attack and decay, and no resonator, so nothing rings and it has no pitch. My first crack had a resonator in it and sounded like a pitched ping, which is why this one has none.

**Dust.** Dust is the one I had to fix. My first dust sounded like cellophane: dense, bright and hard-edged. Dust here is sparse, irregular, dull ticks, each read at a slightly different pitch, and a tone control moves them from dull, like a worn record, to bright.

**Scratch.** A scratch hits once per turn of the record. You set how many scratches are on the record, how many turns one lasts, how much of that it fades, and how much its depth varies from hit to hit. The sound is recorded, not synthesised: eight short excerpts cut from four vinyl-scratch recordings published on Freesound under CC0 1.0. They live in EasyRobot, with the credits in its NOTICE file.

**Hiss.** Noise through a low-pass filter, with independent left and right channels. The tone control moves the cutoff, and the kind control picks tape or vinyl.

## The low-pass filter

A low-pass filter lets the low frequencies through and turns the high ones down, which takes the top off a sound. The pedal has one for your signal, and its screen is a click away from the main knob. It is not the hiss's tone filter above, which only shapes the hiss.

**What it is.** A 2nd-order Butterworth filter, which falls away at 12 dB per octave above the cutoff. It is an integer state-variable section from EasyRobot's `iir` package, one for each channel. The firmware does not design a filter while it runs: the section for each cutoff comes from a table made in advance, 64 entries for the I2S port's 48,046.875 Hz.

**The cutoff.** It runs from 100 Hz to 20 kHz in 64 steps spaced evenly on a log scale, and one detent of the encoder's turn moves one step. A step is about an eighth of an octave, a factor of 1.088 (200 to the power of 1/63). The screen shows whole hertz below 1 kHz and kilohertz above. The default is the step nearest 2 kHz, 2,065 Hz, with the filter off.

**Three modes**, named on the screen:
- **OFF**: the filter is not called at all.
- **INPUT**: your signal is filtered first and the noise is added afterwards, so the hiss, dust and pops stay as bright as they are on a duller signal.
- **GLOBAL**: the signal and the noise are filtered together, after the effects and before the global volume, so the noise goes dull too.

The input gain comes before the INPUT filter.

**No pops when you switch it.** Switching it on or off fades its share over one 64-frame block, 1.33 ms. When it starts, its state is first set to the signal, so it joins without a jump. A new cutoff swaps in from the next block and keeps the filter's state. In bypass the filter fades out and is not called, so the output is the input bit for bit, at an input gain of 0 dB: the input gain still applies in bypass.

**The screen.** A click on the main screen opens it. There, a click cycles OFF, INPUT and GLOBAL, the encoder moves the cutoff, and a long push goes back. Unlike the other screens it does not time out to the main screen. It shows the mode, the cutoff in big digits, the signal path of the current mode as a line of text, and a strip with the waveform that is going out. It is the fourth of the screens in the picture below. The mode and the cutoff are saved with the other settings.

Part 3 adds wow and flutter.

*[← Part 1: Why I built a lofi noise pedal to How long a block takes](/blog/lofi-noise-pedal/) · Part 2 of 4 · [Part 3: Wow and flutter →](/blog/lofi-noise-pedal-part-3/)*
