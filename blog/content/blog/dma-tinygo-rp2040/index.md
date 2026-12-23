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

### Drive a channel yourself

A channel is five registers, 0x40 apart: READ_ADDR, WRITE_ADDR, TRANS_COUNT, CTRL_TRIG, which starts the channel when written, and AL1_CTRL, the same control word whose write does not start it. `NewConfig` builds the control word: enabled, 32-bit transfers, the channel to chain to, the pacing request, and whether the read and write addresses increment. `Setup` loads the addresses, the count and the control word through AL1 so nothing starts, and `Trigger` writes the word that does ([`chan_rp2040.go`](https://github.com/itohio/EasyRobot/blob/a44a3ac67798c23dfd62cdb1a551cb89303fed7a/x/devices/dma/chan_rp2040.go)). The package names two pacing requests, `TREQPIO0TX0`, which is 0, and `TREQPIO0RX0`, which is 4, and `NewConfig` takes any number. Addresses must be aligned to the transfer size; the datasheet leaves that to software, and EasyRobot moves 32-bit words out of `[N]uint32` arrays, which are 4-aligned.

The example is [the `dmacopy` program](https://github.com/itohio/EasyRobot/tree/a44a3ac67798c23dfd62cdb1a551cb89303fed7a/drivers/dmacopy). It touches no pin: it claims a channel, sets it up, starts it, polls BUSY for a bounded number of reads, checks the channel's count and compares the two 256-word buffers word for word, and releases the channel. The copy takes about 1.3 microseconds at 196.8 MHz; the poll limit is far above that and below a second, so a channel that never finishes is reported, not hung on. The destination is cleared before each copy, so a copy that did nothing cannot pass. It uses the permanent request, 63, which is always asserted, so the channel moves a word every clock the bus allows, and chains to its own index, which means no chaining.

The two buffers are package variables, and that matters most: the garbage collector cannot see the addresses the DMA holds, and a package variable never moves and is never freed, while a buffer inside the function could be collected, or sit on a stack that returns, while the channel still moves data. In the I2S port the buffers are fields of the port struct for the same reason, and a package variable keeps the port reachable while it runs.

### The pitfalls

- **Never write the half the DMA may be reading.** An early bug of mine cleared a transmit half the DMA was playing, so a dropped block cut the audio in the middle and clicked. Now taking a block writes no buffer, and a missed block repeats and is counted.
- **Never re-arm a running channel.** EasyRobot's re-arm refuses if either channel of the half is BUSY, and counts it. EasyRobot's reason is that writing a running channel restarts its block at an arbitrary word, and an odd one swaps the channels; the datasheet says only that triggering a running channel has no effect. A late re-arm is a lost block, and it is counted. The port's stats count skips, busy hits, late releases and underruns and overruns of the FIFOs, and their sum, `Hazards()`, must read 0 on a healthy port.
- **The audio core must not run from flash.** While one core erases or programs flash no core may fetch from it, so the port's whole notice path is placed in RAM and may call nothing in flash, and `scripts/check-ramfuncs.sh` fails on a call into flash. TinyGo adds a gotcha on such a path: its nil and bounds checks are calls to panic functions in flash, so the code uses explicit tests and masks.
- **Core 1 and the garbage collector.** Only core 0 runs the runtime and its collector, which does not scan core 1's stack, so a function on core 1 must not allocate, block, sleep, print or touch the heap.
- **No cache to flush for RAM.** The RP2040 has no cache on SRAM; its only cache, 16 KB, is for flash, so coherence matters only when software programs flash.
- **Do not read the addresses mid-transfer.** Erratum RP2040-E12: during a wrapping or non-incrementing transfer the reported address is adjusted downward by the transfers in flight. Read TRANS_COUNT instead, as the port's health checks do.
- **Aborting a channel.** Erratum RP2040-E13: the ABORT bit can clear while transfers are still in flight and a completion interrupt may fire. Clear the channel's interrupt enable before aborting, poll BUSY, not ABORT, then clear the spurious interrupt and restore the enable.
- **Two cores, one allocator.** The DMA interrupt runs on the core that enabled it, and in polled mode only one core may call `Take`.

### Hand the channels to a device

The I2S port needs four channels. In [the `i2spass` pass-through example](https://github.com/itohio/EasyRobot/tree/83bb5b27f17eaa4dcec161525473b37a3385a903/drivers/i2spass) the program claims two pairs, transmit first, so they are channels 0,1 and 2,3, claims the PIO state machines and instruction slots, and passes all three to `i2s.New`. The port claims and releases nothing itself and keeps its channels for the life of the program: it has no Close. Its fast path reads the registers at constant offsets from RAM, so `New` refuses any pair other than 0,1 for transmit and 2,3 for receive, and any PIO state machines other than 0 and 1 from slot 0.

Each direction is a ping-pong. The transmit pair moves a buffer into the PIO transmit FIFO, paced by the FIFO, and the receive pair moves the receive FIFO into a buffer. Each channel's chain-to is the other channel of its pair, and the buffers are two halves of 128 words, 64 frames, in the port struct. When one half finishes the other starts at once, and the CPU must write the finished half's addresses and counts again before the other half finishes: one block time, 1.33 ms at this sample rate. If the CPU is late, the chain starts a channel whose count ran down to 0, which moves nothing, and the block is lost; the port counts it. A self-reloading chain was a deliberate choice not made.

<div><a href="pingpong.svg"><img src="pingpong.svg" width="1100" height="470" loading="lazy" title="Diagram: the ping-pong and the CPU's deadline. Tap for full size." alt="Diagram of the ping-pong. Two chained channels alternate, one half after the other, in the receive and transmit directions. The CPU re-arms the finished half during the block in which the other half moves. 64 frames at this sample rate come to 1.33 milliseconds."></a></div>

The CPU's part is the loop on core 1. `Take` waits for the next block and gives you the received words and the transmit buffer, and `Release` hands them back and notices a late return. The port can notice a finished block by interrupt, through the DMA device's dispatcher, or with `SetPolled(true)`, when `Take` reads the completion bits itself, which is how the example runs the port on the second core:

```go
func audio() {
	if b, err := port.Take(); err == nil { // the first block holds no valid audio
		port.Release(b)
	}
	started.Set(1)
	for {
		b, err := port.Take()
		if err != nil {
			continue
		}
		d, ok := pass.Block(req.Get(), b.RX, b.TX)
		port.Release(b)
		if ok {
			done.Set(d) // last: the window is complete
		}
	}
}
```

On my pedal, in earlier builds, a digital loop through PIO and DMA came back bit-identical, a real capture had no bad word, and `hazards` read 0.

### A smaller example: the badge

The Tufty badge's display uses the same device. At start-up it claims one channel for the pixel stream, halfword transfers paced by the PIO's transmit request, and no file in the badge's code names a DMA register. A screen update starts the stream and waits for it to finish. The pixel stream takes 19.3 ms a frame when the CPU clocks the bytes out itself, and the PIO clocks a byte every 80 ns.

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

