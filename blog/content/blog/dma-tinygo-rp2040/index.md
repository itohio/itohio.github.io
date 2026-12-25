---
title: "DMA in TinyGo: theory, RP2040, ESP32 and the lofi pedal"
date: 2026-12-23T18:59:00+02:00
draft: false
slug: dma-tinygo-rp2040
description: "How DMA works, then DMA in TinyGo on the RP2040 and on the ESP32 family, and how it moves audio through my lofi pedal. With animations and the pitfalls."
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

*Part 1 of 3 · [Part 2: driving a channel, the pitfalls, the device and the badge →](/blog/dma-tinygo-rp2040-part-2/)*


My lofi pedal plays audio at 48,046.875 samples a second, in blocks of 64 frames, and the processor that mixes the noise into it is busy for about 60 percent of each block with every effect on. For the rest of the time it does not move a single sample. Something else does that, and it is the DMA. I wanted to know how that something works, on the RP2040 in the pedal and on the ESP32 chips I use elsewhere, and I wanted to drive it from TinyGo, which has no public DMA API for the RP2040. This post is that journey: what DMA is, how the RP2040's works and what I built on it, how the ESP32 family does the same job in another way, and then the pedal's audio pipeline, where all of it is used at once.

There are animations. They are drawings of the idea, slowed down, and each one says so; they are not captures of a chip.

## What DMA is, and why I wanted it

A processor can copy data from a peripheral to memory itself, one word at a time, and then do nothing else while it does. A DMA controller does the copying instead. It is a small engine with its own connections to the bus, and the processor only tells it what to do: where to read from, where to write to, how many words, and go. The RP2040's datasheet puts it as bulk transfers "on a processor's behalf", leaving the processors free to attend to other tasks or to sleep ([RP2040 datasheet](https://datasheets.raspberrypi.com/rp2040/rp2040-datasheet.pdf), section 2.5). Espressif says the same of the ESP32-S3's: the CPU is not involved in the transfer, "and therefore it becomes more efficient with less workload" ([ESP32-S3 technical reference manual](https://www.espressif.com/sites/default/files/documentation/esp32-s3_technical_reference_manual_en.pdf), chapter 3).

<div><a href="dma-transfer.svg"><img src="dma-transfer.svg" width="1100" height="760" loading="lazy" title="Animation: a transfer of eight words while the CPU does other work. Tap for full size." alt="Animation of a DMA transfer. The CPU lane writes a source, a destination, a count of 8 and go, then shows other work while the DMA channel moves eight words from RAM to a peripheral, one for each request. At count 0 an interrupt reaches the CPU."></a></div>

A transfer is made of a few things, and the same few things show up on every chip:

- **A source and a destination**, and whether each one **increments**. A buffer in RAM does; a peripheral's FIFO, which sits at one address, does not.
- **Pacing.** A peripheral raises a **data request** when it can take or give one more word, and the channel moves a word for each. A transfer between two buffers in RAM needs no pacing and runs as fast as the bus allows.
- **Chaining.** A channel can name another to start the moment it finishes, so one channel loads the settings of the next without the processor.
- **Rings.** An address can wrap at a power-of-two boundary, so a channel reads or writes a circular buffer.
- **Double buffering.** Two channels, each chained to the other, move two buffers in turn: one moves data while the other is reconfigured, so the stream never stops, as long as the processor reconfigures one before the other finishes.

<div><a href="dma-pingpong.svg"><img src="dma-pingpong.svg" width="1100" height="780" loading="lazy" title="Animation: two chained channels in a ping-pong, and what a late CPU costs. Tap for full size." alt="Animation of two DMA channels, A and B, each starting the other when it finishes. The CPU re-arms the idle one in time. In a second pass it is late, the chain starts a channel with count 0, nothing moves and the block is lost and counted."></a></div>

Two things get in the way, and both are real on a board.

**Contention.** The DMA shares the bus with the processors, as two more bus masters. Two masters of the same priority that want the same memory on the same cycle take turns, and a low-priority master may wait for a free cycle.

**Caches.** A data cache that is not coherent with the DMA can hold an old copy of a buffer the DMA just wrote ([Linux DMA API guide](https://docs.kernel.org/core-api/dma-api-howto.html)). The RP2040 has no cache in front of its RAM, so a RAM buffer needs no flush.

## DMA on the RP2040

The RP2040 has one DMA controller with 12 channels, a read and a write master on the bus, and one word moved each clock. A channel is four live registers: the read address, the write address, the transfer count and a control word. The control word picks the transfer size, which addresses increment, the ring, the chain target and the request that paces the channel, and tells you whether it is busy. The same registers appear at four addresses, called aliases, in four orders, and the last register of each alias is a trigger: writing it starts the channel, so an interrupt handler can set up and start the next transfer with a single write. A trigger does nothing if the channel is disabled or already running, and writing zero to one does not start it, which is how a chain of control blocks ends ([datasheet](https://datasheets.raspberrypi.com/rp2040/rp2040-datasheet.pdf), 2.5.1 to 2.5.2). The requests that pace a channel are numbered. The PIO state machines have four transmit and four receive requests each, then come SPI, UART, PWM, I2C, the ADC and the flash streaming port, then four internal timers, and 63 is "permanent", for transfers that should not be paced at all (2.5.3).

TinyGo 0.43.0 has no public DMA API for the RP2040: it has an unexported channel struct and an array of channels, and the only user is SPI write, which starts a transfer and busy-waits on the channel's BUSY bit, with a note from its author to add an API that starts the transfer without waiting. It has no PIO or I2S driver. So the DMA in [EasyRobot](https://github.com/itohio/EasyRobot) is a device of its own, `x/devices/dma`: a resource, not a driver. It hands out channels, owns every DMA register and knows nothing about any peripheral. First I drive a channel myself, then I hand channels to the I2S port, as the [lofi noise pedal](/blog/lofi-noise-pedal/) does for its audio.

<div><a href="owners.svg"><img src="owners.svg" width="1100" height="470" loading="lazy" title="Diagram: who owns what, on the RP2040. Tap for full size." alt="Diagram of who owns what. A program claims DMA channels and PIO state machines from their devices and hands them to the I2S port, which reaches the channels only through the methods of the DMA device. A script checks that no file outside the DMA device names a DMA register."></a></div>

### The device and its rule

The rule behind its shape is mine: DMA owns every DMA register, including the channel interrupt-enable bits and the chip-wide DMA interrupt, and never changes the system clock. The program claims the channels and hands them to the device that needs them, and that device never touches a DMA register. A script enforces it: `scripts/check-dma-owner.sh` fails when any Go file outside `x/devices/dma` names a DMA register, a DMA interrupt constant or the DMA base address. It does not prove that there is no other route to the block, such as an address computed from another constant. The allocator runs on a host too; the register access sits behind the `rp2040` build tag.

`Claim()` returns the lowest free channel and `ClaimPair()` the lowest free chain pair, channels 2k and 2k+1, for a device that chains a channel to its partner, or an error when none is free. The first pair of a fresh chip is 0,1 and the second 2,3. Release refuses a channel that was not claimed. The allocator is not safe for concurrent use: you claim and release at start-up, from one core, and nothing on an audio path calls it. The device can also reserve channels for code outside it, with names for the two channels TinyGo's own SPI transmit path uses, and a control word can set a ring: the read or write address wraps inside a region of 2 to the power 1 to 15 bytes, which is what a free-running capture paces with a request.

Part 2 drives a channel by hand and covers the pitfalls.

*Part 1 of 3 · [Part 2: driving a channel, the pitfalls, the device and the badge →](/blog/dma-tinygo-rp2040-part-2/)*
