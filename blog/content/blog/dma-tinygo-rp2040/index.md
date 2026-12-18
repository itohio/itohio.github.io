---
title: "DMA in TinyGo on the RP2040: claim, drive, hand in"
date: 2026-12-18T03:05:00+02:00
draft: false
slug: dma-tinygo-rp2040
description: "Using the RP2040 DMA from TinyGo: drive a channel yourself, or claim channels and hand them to a device. The pitfalls with sources, and what TinyGo offers."
thumbnail: "thumbnail.png"
codeMaxLines: 35
author: admin
categories:
 - Technology
 - Hardware
tags:
 - TinyGo
 - RP2040
 - DMA
 - PIO
 - EasyRobot
 - Embedded
---

This is how I use the RP2040's DMA from TinyGo. TinyGo 0.43.0 has no public DMA API for the RP2040: it has an unexported channel struct and an array of channels, and the only user is SPI write, which waits for the transfer to finish. So the DMA in [EasyRobot](https://github.com/itohio/EasyRobot) is a device of its own, `x/devices/dma`. It is a resource, not a driver: it hands out channels and owns every DMA register, and it knows nothing about any peripheral. The post has two halves. In the first I drive a channel myself, with the smallest program I could write. In the second the program claims channels and hands them to the I2S port, which is what the [lofi noise pedal](/blog/lofi-noise-pedal/) does for its audio. In between come the pitfalls, each with its source.

<div><a href="owners.svg"><img src="owners.svg" width="1100" height="470" loading="lazy" title="Diagram: DMA as its own device, handed to the device that needs it. Tap for full size." alt="Diagram of who owns what, drawn from the code. A program claims DMA channels and PIO state machines from their devices and hands them to the I2S port, which reaches the channels only through the methods of the DMA device. A script checks that no file outside the DMA device names a DMA register."></a></div>

*Diagram: who owns what. Drawn from the code, not a capture. RP2040 only. Tap for full size.*

## The DMA device and its rule

The RP2040 has one DMA controller with 12 channels. The package keeps the bookkeeping, in an allocator that runs and is tested on a host, and the register access of the channels, behind the `rp2040` build tag. The rule behind its shape is mine: DMA is its own device and owns every DMA register, including the channel interrupt-enable bits and the chip-wide DMA interrupt. The program allocates the channels and hands them to the device that needs them, and a device that uses DMA never reads or writes a DMA register. DMA never changes the system clock either.

A script enforces it. `scripts/check-dma-owner.sh` fails when any Go file outside `x/devices/dma` names a DMA register, a DMA interrupt constant or the DMA base address. On a clean copy of commit 83bb5b2 it answered `check-dma-owner: ok (1609 Go files outside x/devices/dma name no DMA register, reset or base address; 1611 Go files outside x/devices/pio name no PIO register, reset or base address)`. The script says itself what it does not prove: another route to the block, such as an address computed from another constant.

The claim calls are small. `Claim()` returns the lowest free channel. `ClaimPair()` returns the lowest free chain pair, channels 2k and 2k+1, for a device that chains a channel to its partner. The first pair of a fresh chip is 0,1 and the second 2,3. Release refuses a channel that was not claimed. The allocator is not safe for concurrent use: you claim and release at start-up, from one core, and nothing on an audio path calls it.

```go
func (a *Allocator) ClaimPair() (Pair, error) {
	for c := Channel(0); c+1 < Channels; c += 2 {
		if pair := uint16(3) << c; a.claimed&pair == 0 {
			a.claimed |= pair
			return Pair{c, c + 1}, nil
		}
	}
	return Pair{None, None}, fmt.Errorf("dma: no free chain pair of %d channels: %w", Channels, devices.ErrInvalidState)
}
```

## Part 1: drive a channel yourself

A channel is five registers, 0x40 apart: READ_ADDR, WRITE_ADDR, TRANS_COUNT, CTRL_TRIG, which starts the channel when written, and AL1_CTRL, the same control word whose write does not start it. In the device they are methods. `NewConfig` builds the control word: enabled, 32-bit transfers, the channel to chain to, the pacing request, and whether the read and write addresses increment. `Setup` loads the addresses, the count and the control word through AL1, so the channel does not start, and `Trigger` writes the word that does. These are `x/devices/dma/chan_rp2040.go`, lines 43 to 53 and 61 to 69:

```go
func NewConfig(treq uint32, chain Channel, incrRead, incrWrite bool) Config {
	v := uint32(rp.DMA_CH0_CTRL_TRIG_EN) | 2<<rp.DMA_CH0_CTRL_TRIG_DATA_SIZE_Pos |
		uint32(chain)<<rp.DMA_CH0_CTRL_TRIG_CHAIN_TO_Pos | treq<<rp.DMA_CH0_CTRL_TRIG_TREQ_SEL_Pos
	if incrRead {
		v |= rp.DMA_CH0_CTRL_TRIG_INCR_READ_Msk
	}
	if incrWrite {
		v |= rp.DMA_CH0_CTRL_TRIG_INCR_WRITE_Msk
	}
	return Config(v)
}

func (c Channel) Setup(read, write, count uint32, cfg Config) {
	volatile.StoreUint32(reg(c, offRead), read)
	volatile.StoreUint32(reg(c, offWrite), write)
	volatile.StoreUint32(reg(c, offCount), count)
	volatile.StoreUint32(reg(c, offAL1), uint32(cfg))
}

// Trigger writes the control word that starts the channel.
func (c Channel) Trigger(cfg Config) { volatile.StoreUint32(reg(c, offTrig), uint32(cfg)) }
```

The pacing request says what makes the channel move a word. The package names two: `TREQPIO0TX0`, which is 0, and `TREQPIO0RX0`, which is 4. `NewConfig` takes any number. The one the example needs is the permanent request, 63, which is always asserted, so a channel paced by it is not paced: it moves a word every clock the bus allows. A channel chains to its own index to mean no chaining. Addresses must be aligned to the transfer size; the datasheet leaves that to software, and EasyRobot moves 32-bit words out of `[N]uint32` arrays, which are 4-aligned.

The example is `drivers/dmacopy` at commit [a44a3ac](https://github.com/itohio/EasyRobot/tree/a44a3ac67798c23dfd62cdb1a551cb89303fed7a/drivers/dmacopy). It touches no pin and no other peripheral. The program claims a channel, sets it up, starts it, polls the BUSY bit of the control word for a bounded number of reads, checks the channel's count and a word-for-word comparison of two 256-word buffers, and releases the channel. This is `main.go`, lines 43 to 71, with the package comment cut:

```go
// treqPermanent is the data request that is always asserted: a channel paced by it is not paced, it moves a word every clock the bus allows
// (RP2040 datasheet 2.5.3, TREQ_SEL 0x3f).
const treqPermanent = 63

// spinLimit bounds the wait for the channel. The copy is 256 words at one word a clock, about 1.3 us at 196.8 MHz; the limit is far above
// that and below a second, so a channel that never finishes is reported and does not hang the program.
const spinLimit = 1 << 20

// src and dst are package variables (see the package comment). dst is cleared before each copy so that a copy that did nothing cannot pass.
var src, dst [Words]uint32

// copyOnce copies src to dst with one DMA channel and returns what the check found: the first differing word (-1 when none), the channel's
// remaining count, and whether the channel was still busy when the wait ended.
func copyOnce() (word int, count uint32, busy bool, err error) {
	c, err := dma.Chip.Claim()
	if err != nil {
		return 0, 0, false, err
	}
	defer dma.Chip.Release(c)

	dst = [Words]uint32{}
	// The channel chains to itself: its own index means no chaining.
	cfg := dma.NewConfig(treqPermanent, c, true, true)
	c.Setup(uint32(uintptr(unsafe.Pointer(&src[0]))), uint32(uintptr(unsafe.Pointer(&dst[0]))), Words, cfg)
	c.Trigger(cfg)
	for i := 0; i < spinLimit && dma.Busy(c.Control()); i++ {
	}
	return firstMismatch(&src, &dst), c.Count(), dma.Busy(c.Control()), nil
}
```

**I built `dmacopy` from a clean copy of the pushed commit, and it has not been run on a board.**

The two buffers are package variables, and that matters more than anything else in the file. The garbage collector cannot see the addresses the DMA holds. A package variable never moves and is never freed, while a buffer allocated inside the function could be collected, or sit on the stack of a function that returns, while the channel still moves data to or from it. In the I2S port the buffers are fields of the port struct for the same reason, and a package variable keeps the port reachable while it runs.

## The pitfalls

- **Never write the half the DMA may be reading.** An early bug in my driver cleared a transmit half the DMA was playing, so a dropped block cut the audio in the middle and clicked. The fix is that taking a block writes no buffer; a missed block repeats and is counted.
- **Never re-arm a running channel.** EasyRobot's re-arm refuses if either channel of the half is BUSY, and counts it. Its own reason is that writing a running channel restarts its block at an arbitrary word, and an odd one swaps the channels. That reason is EasyRobot's, and I did not find it in the datasheet. What the datasheet says is that triggering a channel that is already running has no effect.
- **A late re-arm is a lost block, and it is counted.** The port's stats count skips, busy hits, late releases and underruns and overruns of the FIFOs, and their sum, `Hazards()`, must read 0 on a healthy port.
- **The audio core must not run from flash.** While one core erases or programs flash, no core may fetch from it. The whole notice path of the port is placed in RAM and may call nothing in flash, and a script, `scripts/check-ramfuncs.sh`, fails on a call into flash. On top of that TinyGo has gotchas on such a path: compiler-inserted nil and bounds checks are calls to panic functions in flash, so the code uses explicit tests and masks.
- **Core 1 and the garbage collector.** Only core 0 runs the runtime and its collector, which does not scan core 1's stack, so a function on core 1 must not allocate, block, sleep, print or touch the heap.
- **No cache to flush for RAM.** The RP2040 has no cache on SRAM. Its only cache is a 16 KB cache for flash, which only affects accesses to flash, so software does not have to consider cache coherence unless it programs flash.
- **Do not read the addresses mid-transfer.** Erratum RP2040-E12: during a wrapping or non-incrementing transfer the reported address is adjusted downward by the transfers in flight. Read TRANS_COUNT instead, as the port's health checks do.
- **Aborting a channel.** Erratum RP2040-E13: the ABORT bit can clear while transfers are still in flight and a completion interrupt may fire. The workaround is to clear the channel's interrupt enable before aborting, then poll the BUSY bit, not the ABORT bit, clear the spurious interrupt and restore the enable.
- **Two cores, one allocator.** The DMA interrupt runs on the core that enabled it, and in polled mode only one core may call `Take`.

## Part 2: hand the channels to a device

The I2S port is the device that needs four channels. The program claims two pairs, the transmit pair first, so they are channels 0,1 and 2,3, claims the PIO state machines and instruction slots, and passes all three to `i2s.New`. The port does not claim or release anything itself, and it keeps its channels for the life of the program: there is no Close. This is `drivers/i2spass/main.go` at commit [83bb5b2](https://github.com/itohio/EasyRobot/tree/83bb5b27f17eaa4dcec161525473b37a3385a903/drivers/i2spass), lines 104 to 118:

```go
	txDMA, err := dma.Chip.ClaimPair() // the port's DMA channels, claimed here and handed over: transmit first (0,1), then receive (2,3)
	if err != nil {
		fatal("dma", err)
	}
	rxDMA, err := dma.Chip.ClaimPair()
	if err != nil {
		fatal("dma", err)
	}
	progPIO, err := pio.PIO0.Claim(i2s.PIOStateMachines, i2s.PIOSlots) // the port's PIO state machines and instruction slots (0,1 and from 0)
	if err != nil {
		fatal("pio", err)
	}
	if port, err = i2s.New(i2s.ClockPins{BCK: 10}, txDMA, rxDMA, progPIO); err != nil {
		fatal("port", err)
	}
```

The hand-in is honest dependency injection, not free assignment. The port's fast path uses the channel numbers as constants, so `New` refuses any pair other than 0,1 for transmit and 2,3 for receive, and any PIO state machines other than 0 and 1 from slot 0. The reason is that the code that notices a finished block runs from RAM and reads the registers at constant offsets.

Underneath, each direction is a ping-pong. The transmit pair moves a buffer into the PIO transmit FIFO, paced by the FIFO, and the receive pair moves the receive FIFO into a buffer, and each channel's chain-to is the other channel of its pair. The buffers are two halves of 128 words, 64 frames, and they live in the port struct. When one half finishes, the other starts at once, and the CPU must write the finished half's addresses and counts again before the other half finishes: one block time, 1.33 ms at this sample rate. That is derived from the register semantics, and the code says it is not measured. If the CPU is late, the chain starts a channel whose count ran down to 0, which moves nothing, and the block is lost; the port counts it. A self-reloading chain was a deliberate choice not made.

<div><a href="pingpong.svg"><img src="pingpong.svg" width="1100" height="470" loading="lazy" title="Diagram: the ping-pong of channels and the CPU's deadline. Tap for full size." alt="Diagram of the ping-pong, drawn from the code. Two chained channels alternate, one half after the other, in the receive and transmit directions. The CPU re-arms the finished half during the block in which the other half moves. The block time of 1.33 milliseconds is derived, not measured."></a></div>

*Diagram: the ping-pong and the CPU's deadline. Drawn from the code, not a capture. Tap for full size.*

The CPU's part is the loop on core 1. `Take` waits for the next block and gives you the received words and the transmit buffer, and `Release` hands them back and notices a late return. The port can notice a finished block in two ways: by interrupt, through the DMA device's dispatcher, or, with `SetPolled(true)`, by `Take` reading the completion bits itself, which is how the example runs the port on the second core:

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

### What the board showed

These are logs of runs on my pedal, at commits earlier than the one above.

- The refactor that moved DMA into its own device changed no bit on the board. A digital loop with no converter sent 4096 frames through PIO and DMA and received them again, and every one of the five steps gave words bit-identical to the baseline, with a lag of 256 words and equal counters. A real capture in the repository checked 382,464 words and found 0 bad.
- With the low-pass filter on, core 1 spent about 74,000 of 262,144 cycles per 64-frame block (the maximum was 75,147) over 63 report lines, and `hazards` was 0 in every line. That figure includes the filter, not only the port.
- On the analog loop, 120-second runs of both the old and the new image had every counter at 0. I have no 10-minute pass-through of the current commit: the 10-minute run that exists is of an earlier commit.

## And on the ESP32-S3

The headline of this post, DMA as a device of its own that is handed to the devices that need it, is true of the RP2040 only. On the ESP32-S3 there is no EasyRobot DMA device. The S3 port wraps TinyGo's `machine.I2S0`, and TinyGo owns GDMA channel 0 for both directions, so the caller cannot hand in a channel.

TinyGo's I2S there is interrupt-driven, with no polled mode. Its ping-pong is a ring of 3 descriptors over 4 buffers of 512 bytes per direction, not two buffers. An underrun plays a silence buffer, with no error and no counter, and an overrun drops samples without telling you. The port copies each word once in each direction, where the RP2040 port hands out the DMA's own buffers. None of it has run on a board.

## What TinyGo gives you on the RP2040

TinyGo 0.43.0 has no public DMA API for the RP2040. Its only user is SPI write, which starts a transfer and then busy-waits on the channel's BUSY bit, with a note from its author to add an API that starts the transfer without waiting. It has no PIO driver and no I2S driver for the RP2040.

## Build it yourself

Each program builds at its own commit. I ran both from clean copies with TinyGo 0.43.0:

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

For `dmacopy` that gave exit 0, 64,956 bytes of flash, 8,140 bytes of RAM and a 130,048-byte UF2 with the MD5 `d4fb458d0ef12b7b6fbf51c2c6a6f5ca`. For the pass-through, check out the other commit:

```sh
git checkout \
83bb5b27f17eaa4dcec161525473b37a3385a903
tinygo build \
  -target=waveshare-rp2040-zero \
  -o i2spass.uf2 \
  ./drivers/i2spass
```

That gave a 173,056-byte UF2 with the MD5 `032e1cd8203b6f573c312a186926b560`. The gate runs from the same checkout:

```sh
bash scripts/check-dma-owner.sh
```

I did not flash either one for this post.
