---
title: "DMA in TinyGo, part 3: the ESP32 family and the lofi pedal"
date: 2026-12-25T18:01:00+02:00
draft: false
slug: dma-tinygo-rp2040-part-3
description: "DMA on the ESP32 family and how it moves audio through my lofi pedal, with the commands to build each program."
thumbnail: "thumbnail.png"
codeMaxLines: 17
author: admin
categories:
 - Technology
 - Hardware
tags:
 - TinyGo
 - RP2040
 - ESP32
 - DMA
 - PIO
 - EasyRobot
 - Embedded
---

*[← Part 2: driving a channel, the pitfalls, the device and the badge](/blog/dma-tinygo-rp2040-part-2/) · Part 3 of 3*

This is part 3 of the DMA post; parts 1 and 2 cover the RP2040.

## DMA on the ESP32 family

The ESP32 chips describe a transfer differently: not by registers holding an address and a count, but by a **list of descriptors in RAM** that the DMA walks. A descriptor is three words: an **owner** bit (the CPU or the DMA) with an end-of-frame bit, the number of valid bytes and the size of the buffer; the buffer's address; and the address of the next descriptor. The original ESP32 has a DMA engine for each peripheral family. The S3 and the C3 have a **general DMA**, GDMA, that any peripheral can use, one at a time per channel ([ESP32-S3 manual](https://www.espressif.com/sites/default/files/documentation/esp32-s3_technical_reference_manual_en.pdf), chapter 3; [ESP32-C3 manual](https://www.espressif.com/sites/default/files/documentation/esp32-c3_technical_reference_manual_en.pdf), chapter 2). A failed owner-bit check or an address outside the DMA's range halts the channel until software resets it. A chain whose last pointer returns to the first is a ring, and that is not a feature of the chip: software builds it.

<div><a href="dma-esp-ring.svg"><img src="dma-esp-ring.svg" width="1100" height="840" loading="lazy" title="Animation: a descriptor ring, and an underrun. Tap for full size." alt="Animation of a ring of three DMA descriptors that point to each other. The DMA reads them in turn while the CPU refills the one that just finished. In a second pass the CPU falls behind and the output plays a silence buffer with no error and no count."></a></div>

On the ESP32-S3 there is no EasyRobot DMA device, and I did not write one. The S3 port wraps TinyGo's `machine.I2S0`, and TinyGo owns GDMA channel 0 for both directions, so the caller cannot hand in a channel. TinyGo's I2S there is interrupt-driven, with no polled mode, and its ping-pong is a ring of 3 descriptors over 4 buffers of 512 bytes per direction. An underrun plays a silence buffer, with no error and no counter, and an overrun drops samples without telling you.

## The pedal's audio pipeline

Now everything above in one machine. The [lofi noise pedal](/blog/lofi-noise-pedal/) takes a line-level signal, adds record noise to it and plays it out. The path is: line in, a PCM1802 converter, PIO and DMA into RAM, the effects on the RP2040's second core, DMA and PIO out of RAM, a PCM5102A converter, line out. How the converters are wired and clocked is in the two posts on the I2S side, [I2S in](/blog/i2s-in-tinygo-rp2040-pcm1802/) and [I2S out](/blog/i2s-out-tinygo-rp2040-pcm5102a/). What the DMA does in between is the ping-pong from the first section, four times over: two chained channels for each direction.

<div><a href="dma-pedal-pipeline.svg"><img src="dma-pedal-pipeline.svg" width="1100" height="800" loading="lazy" title="Animation: blocks moving through the pedal. Tap for full size." alt="Animation of the pedal audio pipeline: ADC, PIO and DMA in, core 1 effects, DMA and PIO out, DAC. Blocks of 64 frames move one step at a time: one is received, one mixed, one sent. A bar shows core 1 busy for about 60 percent of a block."></a></div>

Audio moves in blocks of 64 frames, 128 words. At the board's real rate, 48,046.875 Hz, a block comes to 1.33 milliseconds. While the receive DMA fills one block, core 1 mixes the one before it, and the transmit DMA sends the one before that. A pass-through's latency is therefore about two blocks, 2.7 ms by arithmetic, plus the converters' own delay.

With every effect on, core 1 used a median of 58.3 to 61.0 percent of each block on the pedal, and the worst block 79.5 to 81.2 percent, with nothing dropped. The conditions are in the [pedal post](/blog/lofi-noise-pedal/#how-long-a-block-takes).

A save to flash used to move the output a word out of step with the input, because the restart re-armed an output channel that was still running. Now the I2S never stops for a save, and a running channel is never re-armed.

## Build it yourself

Each program builds at its own commit, with TinyGo 0.43.0:

```sh
git clone \
https://github.com/itohio/EasyRobot
cd EasyRobot
git checkout \
a44a3ac67798c23dfd62cdb1a551cb89303fed7a
tinygo build \
  -target=waveshare-rp2040-zero \
  -o dmacopy.uf2 \
  ./drivers/dmacopy
```

For the pass-through, check out the other commit:

```sh
git checkout \
83bb5b27f17eaa4dcec161525473b37a3385a903
tinygo build \
  -target=waveshare-rp2040-zero \
  -o i2spass.uf2 \
  ./drivers/i2spass
```

*[← Part 2: driving a channel, the pitfalls, the device and the badge](/blog/dma-tinygo-rp2040-part-2/) · Part 3 of 3*
