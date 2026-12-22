---
title: "DMA in TinyGo: theory, RP2040, ESP32 and the lofi pedal"
date: 2026-12-18T03:05:00+02:00
draft: false
slug: dma-tinygo-rp2040
description: "How DMA works, then DMA in TinyGo on the RP2040 and on the ESP32 family, and how it moves audio through my lofi pedal. With animations and the pitfalls."
thumbnail: "thumbnail.png"
codeMaxLines: 35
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

My lofi pedal plays audio at 48,046.875 samples a second, in blocks of 64 frames, one block every 1.33 milliseconds, and the processor that mixes the noise into it is busy for about 60 percent of each block, as I measured it with every effect on. For the rest of the time it does not move a single sample. Something else does that, and it is the DMA. I wanted to know how that something works, on the RP2040 in the pedal and on the ESP32 chips I use elsewhere, and I wanted to drive it from TinyGo, which has no public DMA API for the RP2040. This post is that journey: what DMA is, how the RP2040's works and what I built on it, how the ESP32 family does the same job in another way, and then the pedal's audio pipeline, where all of it is used at once.

There are animations. They are drawings of the idea, slowed down, and each one says so; they are not captures of a chip.

## What DMA is, and why I wanted it

A processor can copy data from a peripheral to memory itself, one word at a time, and then do nothing else while it does. A DMA controller does the copying instead. It is a small engine with its own connections to the bus, and the processor only tells it what to do: where to read from, where to write to, how many words, and go. The RP2040's datasheet puts it as bulk transfers "on a processor's behalf", leaving the processors free to attend to other tasks or to sleep ([RP2040 datasheet](https://datasheets.raspberrypi.com/rp2040/rp2040-datasheet.pdf), section 2.5). Espressif says the same of the ESP32-S3's: the CPU is not involved in the transfer, "and therefore it becomes more efficient with less workload" ([ESP32-S3 technical reference manual](https://www.espressif.com/sites/default/files/documentation/esp32-s3_technical_reference_manual_en.pdf), chapter 3).

<div><a href="dma-transfer.svg"><img src="dma-transfer.svg" width="1100" height="760" loading="lazy" title="Animation: a DMA transfer while the CPU does other work. Tap for full size." alt="Animation of a DMA transfer. The CPU lane writes a source, a destination, a count of 8 and go, then shows other work while the DMA channel moves eight words from RAM to a peripheral, one for each request. At count 0 an interrupt reaches the CPU. An illustration, not a measurement."></a></div>

*Animation: a transfer of eight words, with the CPU doing something else in the meantime. An illustration, slowed down; no durations are measured. Tap for full size.*

A transfer is made of a few things, and the same few things show up on every chip:

- **A source and a destination**, and whether each one **increments**. A buffer in RAM does; a peripheral's FIFO, which sits at one address, does not.
- **A count and a size.** The RP2040 counts transfers of 8, 16 or 32 bits, up to 2^32 minus 1 in one go, and both ends use the same size. The addresses must be aligned to it, and that is the software's job. The ESP32 family counts bytes, in a descriptor, as you will see below.
- **Pacing.** If the DMA ran flat out into a peripheral, data would be lost. So a peripheral raises a **data request** when it can take or give one more word, and the channel moves a word for each. A transfer between two buffers in RAM needs no pacing and runs as fast as the bus allows. The RP2040 counts the requests as credits, so that it can keep as many transfers in flight as the peripheral's FIFO has room for.
- **Completion.** A finished transfer can raise an interrupt. Handling it takes time, though, and a transfer that has stopped is a gap in the data.
- **Chaining.** A channel can name another to start the moment it finishes. That is how a transfer reconfigures itself without the processor: one channel loads the settings of the next.
- **Rings.** An address can wrap at a power-of-two boundary, so a channel reads or writes a circular buffer. On the RP2040 that is a field of the control word.
- **Double buffering.** Two channels, each chained to the other, move two buffers in turn. At any moment one moves data and the other is either ready to start or being reconfigured, so the stream never stops, as long as the processor reconfigures one before the other finishes. The datasheet calls the pipelining of configuration and operation the point of it.

<div><a href="dma-pingpong.svg"><img src="dma-pingpong.svg" width="1100" height="780" loading="lazy" title="Animation: two chained channels in a ping-pong, and a late CPU. Tap for full size." alt="Animation of two DMA channels, A and B, each starting the other when it finishes. The CPU re-arms the idle one in time. In a second pass it is late, the chain starts a channel with count 0, nothing moves and the block is lost and counted. An illustration."></a></div>

*Animation: the ping-pong, and what a late processor costs. An illustration, slowed down. Tap for full size.*

Two things get in the way, and both are real on a board.

**Contention.** The DMA shares the bus with the processors. On the RP2040 each bus master has a priority, high or low, and the DMA's reads and writes are two more masters in that scheme. Two masters of the same priority that want the same memory on the same cycle take turns; masters that want different memory, such as different RAM banks, do not meet. A high-priority master on zero-wait RAM never sees a slowdown from a low-priority one, while a low-priority master may wait for a free cycle. Among the DMA's own channels, requests are served round-robin, and a channel can be marked high priority, which only changes the order in which the DMA schedules its channels. I read these in the datasheet; I did not measure the cost on my boards.

**Caches.** A processor with a data cache that is not coherent with the DMA can hold an old copy of a buffer the DMA just wrote, or leave in the cache what the DMA should have read. The Linux kernel's DMA documentation says it plainly: buffers must not share a cache line with data the CPU writes, or one side's write overwrites the other's ([Linux DMA API guide](https://docs.kernel.org/core-api/dma-api-howto.html)). The RP2040 has no cache in front of its RAM, so for a RAM buffer there is nothing to flush; its one cache is for flash. For the ESP32-S3's external RAM I found no document that gives a procedure, so I do not give one.

## DMA on the RP2040

The RP2040 has one DMA controller with 12 channels, a read and a write master on the bus, and one word moved each clock. A channel is four live registers: the read address, the write address, the transfer count and a control word. The control word picks the transfer size, which addresses increment, the ring, the chain target, the request that paces the channel, and tells you whether it is busy. The same four registers appear at four addresses, called aliases, in four orders, and the last one of each alias is a trigger: writing it starts the channel. So an interrupt handler can set up and start the next transfer with a single write. Writing a trigger does nothing if the channel is disabled or already running, and writing zero to one does not start it, which is how a chain of control blocks ends ([datasheet](https://datasheets.raspberrypi.com/rp2040/rp2040-datasheet.pdf), 2.5.1 to 2.5.2).

The requests that pace a channel are numbered. The PIO state machines have four transmit and four receive requests each, then come SPI, UART, PWM, I2C, the ADC and the flash streaming port, then four internal timers, and 63 is "permanent", for transfers that should not be paced at all (2.5.3). That is the number my first example uses.

Everything else in this section is what I built on that. TinyGo 0.43.0 has no public DMA API for the RP2040: it has an unexported channel struct and an array of channels, and the only user is SPI write, which waits for the transfer to finish. So the DMA in [EasyRobot](https://github.com/itohio/EasyRobot) is a device of its own, `x/devices/dma`. It is a resource, not a driver: it hands out channels and owns every DMA register, and it knows nothing about any peripheral. In the first half I drive a channel myself, with the smallest program I could write. In the second the program claims channels and hands them to the I2S port, which is what the [lofi noise pedal](/blog/lofi-noise-pedal/) does for its audio. In between come the pitfalls, each with its source.

<div><a href="owners.svg"><img src="owners.svg" width="1100" height="470" loading="lazy" title="Diagram: DMA as its own device, handed to the device that needs it. Tap for full size." alt="Diagram of who owns what, drawn from the code. A program claims DMA channels and PIO state machines from their devices and hands them to the I2S port, which reaches the channels only through the methods of the DMA device. A script checks that no file outside the DMA device names a DMA register."></a></div>

*Diagram: who owns what. Drawn from the code, not a capture. RP2040 only. Tap for full size.*

### The DMA device and its rule

The RP2040 has one DMA controller with 12 channels. The package keeps the bookkeeping, in an allocator that runs and is tested on a host, and the register access of the channels, behind the `rp2040` build tag. The rule behind its shape is mine: DMA is its own device and owns every DMA register, including the channel interrupt-enable bits and the chip-wide DMA interrupt. The program allocates the channels and hands them to the device that needs them, and a device that uses DMA never reads or writes a DMA register. DMA never changes the system clock either.

A script enforces it. `scripts/check-dma-owner.sh` fails when any Go file outside `x/devices/dma` names a DMA register, a DMA interrupt constant or the DMA base address. On a clean copy of the version I tested it answered `check-dma-owner: ok (1609 Go files outside x/devices/dma name no DMA register, reset or base address; 1611 Go files outside x/devices/pio name no PIO register, reset or base address)`. The script says itself what it does not prove: another route to the block, such as an address computed from another constant.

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

The device has grown since I first wrote this. It can now reserve a channel for code outside the allocator, with names for the two channels TinyGo's own SPI transmit path uses, so a program that also writes SPI can keep them out of the way. And a control word can set a ring: the read or write address wraps inside a region of 2 to the power 1 to 15 bytes, which is what a free-running capture paces with a request. Both are covered by host tests; I have not run a ring on a board.

### Drive a channel yourself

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

The example is [`drivers/dmacopy`](https://github.com/itohio/EasyRobot/tree/a44a3ac67798c23dfd62cdb1a551cb89303fed7a/drivers/dmacopy). It touches no pin and no other peripheral. The program claims a channel, sets it up, starts it, polls the BUSY bit of the control word for a bounded number of reads, checks the channel's count and a word-for-word comparison of two 256-word buffers, and releases the channel. This is `main.go`, lines 43 to 71, with the package comment cut:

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

### The pitfalls

- **Never write the half the DMA may be reading.** An early bug in my driver cleared a transmit half the DMA was playing, so a dropped block cut the audio in the middle and clicked. The fix is that taking a block writes no buffer; a missed block repeats and is counted.
- **Never re-arm a running channel.** EasyRobot's re-arm refuses if either channel of the half is BUSY, and counts it. Its own reason is that writing a running channel restarts its block at an arbitrary word, and an odd one swaps the channels. That reason is EasyRobot's, and I did not find it in the datasheet. What the datasheet says is that triggering a channel that is already running has no effect.
- **A late re-arm is a lost block, and it is counted.** The port's stats count skips, busy hits, late releases and underruns and overruns of the FIFOs, and their sum, `Hazards()`, must read 0 on a healthy port.
- **The audio core must not run from flash.** While one core erases or programs flash, no core may fetch from it. The whole notice path of the port is placed in RAM and may call nothing in flash, and a script, `scripts/check-ramfuncs.sh`, fails on a call into flash. On top of that TinyGo has gotchas on such a path: compiler-inserted nil and bounds checks are calls to panic functions in flash, so the code uses explicit tests and masks.
- **Core 1 and the garbage collector.** Only core 0 runs the runtime and its collector, which does not scan core 1's stack, so a function on core 1 must not allocate, block, sleep, print or touch the heap.
- **No cache to flush for RAM.** The RP2040 has no cache on SRAM. Its only cache is a 16 KB cache for flash, which only affects accesses to flash, so software does not have to consider cache coherence unless it programs flash.
- **Do not read the addresses mid-transfer.** Erratum RP2040-E12: during a wrapping or non-incrementing transfer the reported address is adjusted downward by the transfers in flight. Read TRANS_COUNT instead, as the port's health checks do.
- **Aborting a channel.** Erratum RP2040-E13: the ABORT bit can clear while transfers are still in flight and a completion interrupt may fire. The workaround is to clear the channel's interrupt enable before aborting, then poll the BUSY bit, not the ABORT bit, clear the spurious interrupt and restore the enable.
- **Two cores, one allocator.** The DMA interrupt runs on the core that enabled it, and in polled mode only one core may call `Take`.

### Hand the channels to a device

The I2S port is the device that needs four channels. The program claims two pairs, the transmit pair first, so they are channels 0,1 and 2,3, claims the PIO state machines and instruction slots, and passes all three to `i2s.New`. The port does not claim or release anything itself, and it keeps its channels for the life of the program: there is no Close. This is [`drivers/i2spass/main.go`](https://github.com/itohio/EasyRobot/tree/83bb5b27f17eaa4dcec161525473b37a3385a903/drivers/i2spass), lines 104 to 118:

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

#### What the board showed

These are logs of runs on my pedal, of earlier builds than the one above.

- The refactor that moved DMA into its own device changed no bit on the board. A digital loop with no converter sent 4096 frames through PIO and DMA and received them again, and every one of the five steps gave words bit-identical to the baseline, with a lag of 256 words and equal counters. A real capture in the repository checked 382,464 words and found 0 bad.
- With the low-pass filter on, core 1 spent about 74,000 of 262,144 cycles per 64-frame block (the maximum was 75,147) over 63 report lines, and `hazards` was 0 in every line. That figure includes the filter, not only the port.
- On the analog loop, 120-second runs of both the old and the new image had every counter at 0. I have no 10-minute pass-through of the current commit: the 10-minute run that exists is of an earlier commit.

### What TinyGo gives you on the RP2040

TinyGo 0.43.0 has no public DMA API for the RP2040. Its only user is SPI write, which starts a transfer and then busy-waits on the channel's BUSY bit, with a note from its author to add an API that starts the transfer without waiting. It has no PIO driver and no I2S driver for the RP2040.

### A smaller example: the badge

The Tufty badge's display shows the other way to use the same DMA, without the device. Its code pushes pixels to the screen through a PIO state machine fed by one channel, set up with raw registers (channel 10, halfword transfers, paced by the PIO's transmit request), and then waits for it to finish. The pixel stream took 19.3 ms a frame when the CPU clocked the bytes out itself, and the author's comment in the code gives 80 ns a byte for the PIO; those are the code's own comments, not figures I checked. The point for this post is that the badge starts a transfer and then waits for it, so the processor is not doing other work in the meantime, which is the opposite of the first animation. The badge does not use EasyRobot's DMA device; moving it onto that device is not done.

## DMA on the ESP32 family

The ESP32 chips do the same job differently, and which way depends on the chip. In every case the transfer is not described by registers holding an address and a count. It is described by a **list of descriptors in RAM**, and the DMA walks the list.

### The original ESP32

The original ESP32 has a DMA engine for each peripheral family. The I2S has its own, each of its two I2S blocks "powered by a DMA channel"; the SPI controllers share two; the UARTs have another ([ESP32 technical reference manual](https://www.espressif.com/sites/default/files/documentation/esp32_technical_reference_manual_en.pdf), chapter 2). A descriptor is three words. The first holds an **owner** bit (the CPU or the DMA), an end-of-frame bit, the number of valid bytes and the size of the buffer; the second is the buffer's address; the third is the address of the next descriptor, zero at the end of the list. You write the first descriptor's address into the peripheral's link register and set a start bit, which clears itself. The addresses and sizes must be word-aligned.

### The ESP32-S3 and the ESP32-C3: GDMA

The newer chips replaced the per-peripheral engines with a **general DMA** that any peripheral can use. The ESP32-S3 has ten channels, five transmit and five receive, shared by SPI2, SPI3, UART through UHCI, I2S0, I2S1, LCD and camera, AES, SHA, the ADC and the RMT; a register on each channel picks which peripheral it serves, and while a channel serves one, no other can ([ESP32-S3 manual](https://www.espressif.com/sites/default/files/documentation/esp32-s3_technical_reference_manual_en.pdf), chapter 3). The ESP32-C3 has six, three each way ([ESP32-C3 manual](https://www.espressif.com/sites/default/files/documentation/esp32-c3_technical_reference_manual_en.pdf), chapter 2). I have read only those two; I did not read the manuals of the other chips of the family.

The descriptor is the same three words, with the owner bit cleared by the hardware when a receive buffer is done, and an end-of-frame bit that raises an interrupt when the data of that descriptor has been sent or received. After an interrupt, the address of the last descriptor tells software which ones are used, so it can refill them. The checks are strict: a failed owner-bit check or an address outside the DMA's range raises a descriptor error and **the channel halts** until software resets it. The S3 can reach internal RAM, and external RAM only in burst mode with 16, 32 or 64-byte blocks and receive buffers aligned to the block. And a running transfer can be extended: a Restart function appends descriptors to a list that is nearly finished, which a hand-edited next pointer cannot do safely. Channels are prioritised from 0 to 9, with round-robin among equals.

A descriptor list is a chain, and a chain whose last pointer returns to the first is a ring. That is not a feature of the chip, as far as I can tell from the manual, it is something software builds.

<div><a href="dma-esp-ring.svg"><img src="dma-esp-ring.svg" width="1100" height="840" loading="lazy" title="Animation: a ring of three descriptors. Tap for full size." alt="Animation of a ring of three DMA descriptors that point to each other. The DMA reads them in turn while the CPU refills the one that just finished. In a second pass the CPU falls behind and the output plays a silence buffer with no error and no count. An illustration, not run on a board."></a></div>

*Animation: a descriptor ring, and an underrun. An illustration; it shows how TinyGo's I2S for the ESP32-S3 is built, which I read and did not run on a board. Tap for full size.*

### What TinyGo does, and what EasyRobot's port does

The headline of the RP2040 half, DMA as a device of its own that is handed to the devices that need it, is true of the RP2040 only. On the ESP32-S3 there is no EasyRobot DMA device. The S3 port wraps TinyGo's `machine.I2S0`, and TinyGo owns GDMA channel 0 for both directions, so the caller cannot hand in a channel.

TinyGo's I2S there is interrupt-driven, with no polled mode. Its ping-pong is a ring of 3 descriptors over 4 buffers of 512 bytes per direction, not two buffers. An underrun plays a silence buffer, with no error and no counter, and an overrun drops samples without telling you. The port copies each word once in each direction, where the RP2040 port hands out the DMA's own buffers. None of it has run on a board.

There is no ESP32 DMA device in EasyRobot, and I did not write one: the port gets its audio through TinyGo's I2S. ESP-IDF's own I2S driver exposes more, with a buffer count and a frame count per buffer you choose, callbacks for each finished buffer and a callback when a queue overflows; TinyGo's gives you none of those. I have not run either on a board for this post.

## The pedal's audio pipeline

Now everything above in one machine. The [lofi noise pedal](/blog/lofi-noise-pedal/) takes a line-level signal, adds record noise to it and plays it out. The path is: line in, a PCM1802 converter, PIO and DMA into RAM, the effects on the RP2040's second core, DMA and PIO out of RAM, a PCM5102A converter, line out. How the converters are wired and clocked is in the two posts on the I2S side, [I2S in](/blog/i2s-in-tinygo-rp2040-pcm1802/) and [I2S out](/blog/i2s-out-tinygo-rp2040-pcm5102a/). What the DMA does in between is the ping-pong from the first section, four times over: two chained channels for each direction.

<div><a href="dma-pedal-pipeline.svg"><img src="dma-pedal-pipeline.svg" width="1100" height="800" loading="lazy" title="Animation: the audio pipeline of the lofi pedal. Tap for full size." alt="Animation of the pedal audio pipeline: ADC, PIO and DMA in, core 1 effects, DMA and PIO out, DAC. Blocks of 64 frames move one step at a time: one is received, one mixed, one sent. A bar shows core 1 busy for about 61 percent of a block. An illustration."></a></div>

*Animation: blocks moving through the pedal. An illustration; the 61 and 81 percent are the figures measured on the pedal and published in its post. Tap for full size.*

Audio moves in blocks of 64 frames, 128 words. At the rate the board really makes, 48,046.875 Hz, a frame is 20.8 microseconds and a block is 1.33 milliseconds; that is arithmetic on the sample rate, and EasyRobot's code says itself that it is not measured. While the receive DMA fills one block, core 1 mixes the one before it, and the transmit DMA sends the one before that. When a half is done, the chain starts the other at once and the CPU has one block time to re-arm the finished half. A pass-through's latency is therefore about two blocks, 2.7 ms in this arithmetic, plus the converters' own delay, which I did not look up. EasyRobot's I2S code says "about two blocks" and states it as derived.

What the processor does with the time it has: in my measurements on the pedal, with every effect on, core 1 used a median of 61.0 and 58.3 percent of each block in two runs of about two minutes, and the worst block 79.5 and 81.2 percent, with nothing dropped. That is in the [pedal post](/blog/lofi-noise-pedal/#how-long-a-block-takes), with the conditions. A separate record of an earlier build, with the low-pass on, put the audio core at about 74,000 of 262,144 cycles per block; that is a different build and different settings, so I do not put the two side by side as one number.

The pedal's rule that goes with this is the one from the pitfalls: the DMA is never re-armed while it runs, and a save to flash never stops the I2S. A save used to move the output a word out of step with the input, because the restart re-armed an output channel that was still running; now the I2S never stops for a save and a running channel is never re-armed.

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
