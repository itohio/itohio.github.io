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

## Wow and flutter

On a real record or tape the speed is never quite steady. A slow drift of the speed, under about 6 Hz, is called wow. A fast one, above that, is flutter. Speed is pitch, so a note that should hold wavers a little in pitch. The 6 Hz split is from Metzler's Audio Measurement Handbook. A part that turns n times a second makes a speed wobble at n Hz, so a cassette capstan, 0.6 cm round at 4.76 cm/s, turns 7.9 times a second and flutters at about 8 Hz.

The warp above moves the noise. Wow and flutter move your own signal, and only while MODULATION is ON and the footswitch is not in bypass. They are three rows in the MODULATION list, next to ON/OFF, DEPTH and MODE. With all three at 0 the stage returns before it touches a sample, so, once the stage has ramped out (within about a block after the last one goes to 0), the signal is bit for bit what it was.

<div>
<a href="wow.svg"><img src="wow.svg" width="1100" height="580" loading="lazy" title="The delay line behind wow and flutter. Tap for full size." alt="A delay line of 512 samples per channel: your signal is written at the write point, read back at a read point a delay d behind it, and the read point is moved by the sum of a slow wow wave and a fixed 8 Hz flutter wave; the AMP gain then dips with the slow wave and the signal goes on to the effects"></a>
</div>

**How the pitch is made.** The signal is written into a delay line, a ring of 512 samples per channel, 10.7 ms. It is read back a short delay behind the write point, and the delay is moved. A read point that moves away from the write point plays the signal a little slower and lowers the pitch, and one that moves closer raises it. The delay is the centre plus the wow plus the flutter, and the centre is the two swings plus two samples, so the read point never gets closer than two samples to the write point. A new delay is worked out once per 64-frame block, and the delay moves in a straight line to it over the block. The sample at the read point is a straight-line mix of the two samples on either side of it. Left and right use the same delay.

**Wow follows the record.** The slow wave is the warp's wave: a cosine of MODE times the record's turn, at the speed of the scratch, 33⅓, 45 or 78 rpm. So the wow comes MODE times a turn: 0.56 Hz at 33⅓ rpm and MODE 1, 4.4 Hz at MODE 8. The flutter has a clock of its own at a fixed 8 Hz, and ignores the rpm and the MODE.

**PITCH** is the peak speed change, in 11 settings, 0 to 10, from 0 to 1.6 percent: 0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.55, 0.75, 1.1 and 1.6. A speed change of 1 percent is 17 cents, so the top step swings the pitch about 27 cents either way, a quarter of a semitone. The screen says 0 CLEAN at one end and 1.6 TIRED at the other. The first settings are small on purpose. Moore, Mariathasan and Sek (2019, Trends in Hearing 23) measured how small a pitch wobble young listeners with normal hearing can just detect: 2.3 Hz on a 1 kHz tone wobbling at 2 Hz, which is 0.23 percent. I put the first settings under that, the middle settings at a working cassette deck, 0.1 to 0.3 percent (from the lo-fi tape guide at tunaryinstruments.com), and the top at a tired one. I have not checked those deck figures against their sources. The size of the swing in samples depends on the MODE: at 33⅓ rpm and MODE 1, the top step moves the read point 220 samples either way, 4.6 ms, and a higher MODE shrinks that, so the same percent of speed is heard at any MODE.

**AMP** is a dip in the level that follows the same slow wave: 0 dB at the top of the wave, the whole dip at the bottom, never louder than with AMP off. It has 11 settings, from 0 to 12 dB: 0, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 10 and 12. The screen shows it as −1.5 DB and so on, from 0 CLEAN to 12 DEEP. The gain moves smoothly across each block. AMP uses no delay line: with PITCH and FLUTTER at 0 the signal is not delayed at all.

**FLUTTER** is the peak speed change of the 8 Hz wave, in 11 settings from 0 to 0.6 percent: 0, 0.03, 0.06, 0.09, 0.12, 0.16, 0.2, 0.26, 0.34, 0.45 and 0.6. The top step is about 10 cents. The screen title says FLUTTER 8 HZ and the ends are 0 CLEAN and 0.6 WORN. It goes into the same delay as the wow, so the read point makes both movements at once.

**What it costs in time.** While PITCH or FLUTTER is on, the sound comes out a little later than it went in, by the centre of the delay. At 33⅓ rpm and MODE 1 that is 228 samples, 4.7 ms, at the top of both, and 8 samples, 0.16 ms, with only FLUTTER at its top. With only AMP there is no delay. All this is arithmetic from the constants, not a measurement.

**Starting and stopping.** When wow starts, the delay starts at 0, which is your input unchanged, and the delayed signal is at its full share from the start. The delay then moves out to where the wave is, and a knob turn moves it the same way: by at most two samples per block, so it glides instead of clicking. Only stopping fades: the delayed share fades out over a block. The three depths and the rest of MODULATION are saved with the other settings.

<div>
<a href="oled-wow.png"><img src="oled-wow.png" width="2112" height="272" loading="lazy" title="The MODULATION list and the PITCH, AMP and FLUTTER screens. Tap for full size." alt="Four screens of the pedal drawn by its own screen code: the MODULATION list with PITCH 0.3 percent, AMP minus 1.5 dB and FLUTTER 0.12 percent, then the PITCH, AMP and FLUTTER screens, each with a dial, the value, and its two ends"></a>
</div>

## The screen and the controls

The OLED is 128×64 pixels and one bit deep, so there is no room for a panel of small knobs. The controls are a tree. Turn the encoder to move or to change a value, push to go in, long-push to go up one level. The main screen is one big knob. Every effect has its own list, and each list ends with a DEFAULT row that puts that effect back to its built-in values. The settings screen has a PLAY, MUTE or SOLO row for each effect, the input gain, and which way the bypass switch works.

<div>
<a href="oled-screens.png"><img src="oled-screens.png" width="1600" height="560" loading="lazy" title="Six real screens. Tap for full size." alt="Six screens of the pedal drawn by its own screen code: the main volume knob, the menu, the pops list, the low-pass screen with the live waveform, the settings list, and the scratch list"></a>
</div>

These are real frames from the pedal's drawing code, enlarged four times, not mock-ups. The low-pass screen draws the waveform that is actually going out, which is why it has a strip: core 1 writes what it sends into a ring, and core 0 reads it to draw.

**Against burn-in.** The main screen and the low-pass screen are the two that stay lit while I play, so they move now and then: once a minute the picture is drawn at its place or one pixel to the right, down, or both, at random, and it may stay where it was. The sequence is the same at every power-up, because the board has no clock to seed it from. The menus, the lists and the value pages stay where they are. The BYPASS badge and the low-pass strip's box sit one pixel in from the right and bottom edge, so a move never takes a lit pixel off the panel.

The toggle is the bypass. In bypass the clean signal passes unchanged; at an input gain of 0 dB it is the input, bit for bit.

## TinyGo, and the bugs worth telling

The hard part of TinyGo was the audio core. One allocation on core 1 ends with the garbage collector running on a tiny stack, and a hard fault.

**A closure that crashed the audio core.** The converter's left-justified realign function had a small closure in it. Go on a computer keeps such a closure on the stack; TinyGo put it on the heap, core 1 allocated in the audio path, and a garbage collection then hard-faulted it a couple of seconds after boot. The fix was to index the block directly ([EasyRobot commit cf1693a7](https://github.com/itohio/EasyRobot/commit/cf1693a7)). The lesson: a test of zero allocations passed on the computer even with the buggy code. The check that counts is a build that fails if the audio function can reach the allocator, and that is now the `check-allocs.sh` script.

**A faulty DAC module.** My first DAC was a CJMCU-4344. Its output was full-swing rectangles on both channels, with the signal only in their average. A capture of BCK, LRCK and the data pin showed the board was sending exactly the right words, so the fault was between the pins and the chip. A PCM5102A played a clean 1 kHz sine on the left and 2 kHz on the right.

**The save glitch.** Saving settings used to fade the output, stop the I2S, write the flash and start it again. On the board, each save moved the output a word out of step with the input, so the channels got mixed. The cause was in the restart, where the DMA re-armed an output channel that was still running. The fix was two rules: the I2S never stops for a save (the RAM routine above), and a running DMA channel is never re-armed.

**The OLED's I2C divider.** TinyGo runs the RP2040 at 200 MHz, not the Pico SDK's 125, and the firmware then moves the system clock for the audio. The I2C divider assumed 200 MHz, so the screen bus is configured after the clock move with a corrected rate.

## Build it

The pedal is TinyGo firmware for the RP2040-Zero (TinyGo 0.43.0), on top of EasyRobot and tinygui, with the wiring tables above. The code is on GitHub: [itohio/lofi-pedal](https://github.com/itohio/lofi-pedal).

## What is next

From the same bench: I also built a few small tools for making music, in my ITOHI Tools toolbox. [Sketch Builder](https://itohio.sintra.site/sketch-builder/index) composes, rehearses and performs ambient/lofi/post-rock sketches in the browser, with a steel drum, Plinky and Koala among its instruments, and tabs and notation; it runs client-side and saves in your browser. [Rhythm & Melody Generator](https://itohio.sintra.site/rhythm-melody/index) generates rhythms and melodies from music-theory constraints, lets you rate them, and exports MIDI. [Retrieval Trainer](https://itohio.sintra.site/retrieval-trainer/index) trains memory retrieval with rhythm and pitch.
