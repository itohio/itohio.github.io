---
title: "DMA in TinyGo, part 2: driving a channel, the pitfalls and the badge"
date: 2026-12-25T18:00:00+02:00
draft: false
slug: dma-tinygo-rp2040-part-2
description: "Driving an RP2040 DMA channel yourself, the pitfalls, how to hand the channels to a device, and a smaller example on the badge."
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

*[← Part 1: What DMA is and the RP2040 device](/blog/dma-tinygo-rp2040/) · Part 2 of 3 · [Part 3: the ESP32 family, the pedal and building it →](/blog/dma-tinygo-rp2040-part-3/)*

This is part 2 of the DMA post; part 1 explains what DMA is and the RP2040 device.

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

Part 3 moves to the ESP32 family and the lofi pedal.

*[← Part 1: What DMA is and the RP2040 device](/blog/dma-tinygo-rp2040/) · Part 2 of 3 · [Part 3: the ESP32 family, the pedal and building it →](/blog/dma-tinygo-rp2040-part-3/)*
