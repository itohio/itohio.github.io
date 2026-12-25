---
title: "Lofi noise pedal in TinyGo, part 4: The screen and the controls to What is next"
date: 2026-12-25T18:04:00+02:00
draft: false
slug: lofi-noise-pedal-part-4
description: "The OLED is 128×64 pixels and one bit deep, so there is no room for a panel of small knobs."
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

*[← Part 3: Wow and flutter](/blog/lofi-noise-pedal-part-3/) · Part 4 of 4*

This is part 4 of the lofi pedal post; parts 1 to 3 cover the hardware, the noise and the wow and flutter.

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

*[← Part 3: Wow and flutter](/blog/lofi-noise-pedal-part-3/) · Part 4 of 4*
