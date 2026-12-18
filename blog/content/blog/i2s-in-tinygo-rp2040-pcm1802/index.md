---
title: "I2S in with TinyGo: reading a PCM1802 on an RP2040"
date: 2026-12-18T01:45:00+02:00
draft: false
slug: i2s-in-tinygo-rp2040-pcm1802
description: "Reading a PCM1802 ADC over I2S in TinyGo on an RP2040: PIO makes the clocks, DMA moves the words, and drawn waveforms show the left-justified frame."
thumbnail: "thumbnail.png"
codeMaxLines: 35
author: admin
categories:
 - Technology
 - Hardware
tags:
 - TinyGo
 - RP2040
 - I2S
 - Audio
 - PIO
 - DMA
 - PCM1802
 - EasyRobot
---

This is the input half of my [lofi noise pedal](/blog/lofi-noise-pedal/): how an RP2040 reads a PCM1802 ADC over I2S in TinyGo. TinyGo 0.43.0 has no I2S for the RP2040, so the code is the I2S device in [EasyRobot](https://github.com/itohio/EasyRobot): PIO makes the clocks and shifts the bits in, and DMA moves the words into RAM. The example is `drivers/i2spass` at commit [83bb5b2](https://github.com/itohio/EasyRobot/tree/83bb5b27f17eaa4dcec161525473b37a3385a903/drivers/i2spass). It reads the ADC, sends what it hears to a DAC and prints the input and output levels once a second.

<div><a href="frame.svg"><img src="frame.svg" width="1100" height="560" loading="lazy" title="Diagram: one frame from the PCM1802. Tap for full size." alt="Diagram of one I2S frame from the PCM1802, drawn from the datasheet and the code. In the left-justified format the word clock is high for the left word and the first data bit appears at its edge. Below, the I2S format has the word clock low for the left word and the first bit one bit clock later."></a></div>

*Diagram: one frame from the PCM1802 in its two formats. Drawn from the datasheet and the code, not a capture. Tap for full size.*

## Who makes which clock

The RP2040 is the master. It makes the master clock MCLK (256 times the sample rate), the bit clock BCK (64 times) and the word clock LRCK (once per sample) from one PIO clock divider, and starts them in the same cycle. The PCM1802 is a slave: it takes MCLK on its SCKI pin, BCK and LRCK, and drives its data pin DOUT. Because the three clocks are integer divisions of one clock that starts together, they cannot drift against each other, and the chip needs them in step, though not in any particular phase.

The numbers come out of the system clock. I run it at 196.8 MHz (the PLL multiplies 12 MHz by 82 to 984 MHz, then divides by 5 and by 1). The PIO divider is 8, so a state machine runs at 24.6 MHz, one BCK period is 8 of its cycles and a frame is 64 BCK periods:

- sample rate 196,800,000 / 4096 = **48,046.875 Hz**;
- BCK 3,075,000 Hz;
- MCLK 12,300,000 Hz.

That is 0.098 % (976.6 ppm) above 48 kHz. Asking for exactly 48 kHz at 200 MHz needs a divider of 8, which gives 48,828.125 Hz and is refused by the port's default limit of 2,000 ppm. I decided that 0.1 % off is fine in return for an integer divider, because a fractional PIO divider stretches some periods from n to n+1 cycles and the jitter is worse for small n. The consequence is that anything you design from 48 kHz, a tone or a filter cutoff, is 0.098 % off, so `SampleRate()` returns the exact value as a float64.

The chip accepts this. At 256 times the sample rate its master clock may be 4.096 to 24.576 MHz and the rate 16 to 96 kHz. My 12.3 MHz and 48,046.875 Hz are inside, and so is the BCK period: the chip needs at least 150 ns, mine is 325.2 ns.

## The wire

The PCM1802 has two pins, FMT1 and FMT0, that choose the format. `00` is 24-bit **left-justified**, `01` is 24-bit **I2S**. The first diagram shows both.

- **Left-justified:** LRCK high means the left word, and the first bit, the most significant, appears at the LRCK edge. Bits 1 to 24 follow, most significant first.
- **I2S:** LRCK low means the left word, and the first bit comes one BCK after the LRCK edge.

Each word sits in a 32-bit slot, so a frame is 64 BCK periods. After bit 24 the datasheet's figure draws no data, so the 8 bits are not specified. EasyRobot's code assumes they are zero and counts any block where they are not (`rxbad`). In the logs of my pedal's runs they were zero, with one count in the first second of a 63-second run. An older driver counted 1 or 2 a second at full scale, and I never settled why. I would not call it a promise from the chip.

The chip changes DOUT after the BCK falling edge, between 10 ns before and 20 ns after it. The port reads DOUT in the third state machine cycle of the high phase of BCK: 81 ns after BCK rises, 244 ns after the falling edge that launched the bit.

<div><a href="bit-clock.svg"><img src="bit-clock.svg" width="1100" height="450" loading="lazy" title="Diagram: one bit clock period, in nanoseconds. Tap for full size." alt="Diagram of one 325 nanosecond bit clock period, drawn from the code and the datasheet. The master clock has four periods in it, the bit clock is low for 162.6 nanoseconds and then high, and the RP2040 reads the data 244 nanoseconds after the falling edge."></a></div>

*Diagram: one bit clock period in nanoseconds. Drawn from the code and the datasheet; the sample point is derived from the PIO program, not measured. Tap for full size.*

That 244 ns is arithmetic: I have not put a scope on the real board, so I do not know its real margin.

## The straps

The PCM1802 is configured by pins, not registers, so the code cannot set its format. The device in EasyRobot, `x/devices/pcm1802`, tells the I2S port where the data pin is and how the chip frames its data, and states the straps the board must match:

| Pin | Level | Meaning |
|---|---|---|
| MODE1:0 | 00 | slave, ratio found automatically |
| FMT1:0 | 00 | 24-bit left-justified |
| OSR | 0 | 64 times oversampling |
| BYPAS | 0 | high-pass filter on |
| FSYNC | 1 | tied high |
| PDWN | 1 | powered |

On my PCM1802 board the FMT0 pad is open, so the chip sends left-justified data, and the pedal post says the same. Bridge the pad high and it sends I2S. A control pin that floats reads low, because the chip has a typical 50 kΩ pulldown on it. The debugging records of the port say a format mismatch looked like data one bit late with the sign bit lost; I have not reproduced that here.

## Words in memory

The PIO shifts the bits in most significant first and pushes a 32-bit word every 32 bits. A word holds the 24-bit two's-complement sample in its top 24 bits, and the low 8 bits are ignored. The port interleaves the channels: left word, right word, left word and so on. A block is 64 frames, 128 words.

<div><a href="words.svg"><img src="words.svg" width="1100" height="430" loading="lazy" title="Diagram: from the pin to a signed sample. Tap for full size." alt="Diagram of the path of the data, drawn from the code. The PCM1802 data pin goes to a PIO state machine, through the receive FIFO and two DMA channels into a block in RAM, and the program takes the block and shifts each word right by 8 to get a signed 24-bit sample."></a></div>

*Diagram: from the pin to a signed sample. Drawn from the code, not a capture. Tap for full size.*

The port sets the shift direction itself. The reset value of the PIO's IN_SHIFTDIR is shift right, and leaving it would have bit-reversed every word, so the code writes shift left and a push threshold of 32. To get a sample, shift the word right by 8, which keeps the sign:

```go
func Unpack(dst []int32, src []uint32) int {
	n := min(len(dst), len(src))
	for i := range n {
		dst[i] = int32(src[i]) >> slotShift
	}
	return n
}
```

`slotShift` is 32 minus 24, which is 8. `i2s.Split` does the same and separates the two channels. `Unpack` is `x/devices/i2s/frame.go`, lines 14 to 20.

## Reading it in TinyGo

The example sets up like this. BCK is GP10 and LRCK is always the pin after it, GP11. The ADC's data pin is GP13 and its master clock is GP14. The DAC's data pin is GP12. The code is `drivers/i2spass/main.go`, lines 101 to 136, with the DAC left out and marked:

```go
	if err = sysclock.Set(sysclock.MHz196_8); err != nil { // the owner's clock, once, before anything is configured from it: divider 8, 48,046.875 Hz
		fatal("system clock", err)
	}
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
	adc, err := pcm1802.New(port, pcm1802.Config{DOUT: 13, MCLK: 14, Format: i2s.LeftJustified}) // the PCM1802 board's FMT0 pad is open
	if err != nil {
		fatal("adc", err)
	}
	// … the DAC is set up here the same way, with pcm5102a.New (GP12) …
	if err = port.SetPolled(true); err != nil {
		fatal("polled", err)
	}
	if err = port.Configure(cfg); err != nil {
		fatal("configure", err)
	}
	if err = port.Start(); err != nil {
		fatal("start", err)
	}
	core1.Start(audio)
```

Three things in it are worth knowing.

- **The port always runs both directions.** `Configure` refuses unless both a receive and a transmit line were declared, so an input-only program still has to declare a transmit pin.
- **The pins must differ.** The port refuses an MCLK pin that is also a data pin.
- **Polled mode** means core 1 spins in `Take` and services the DMA itself, and the pedal does the same.

The audio loop on core 1 is `main.go`, lines 53 to 69. Its `b.TX` is the output half, which the output post will cover:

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

The first block holds no valid audio, and the program throws it away. After that, `Take` gives the newest block of received words in `b.RX` until the next `Release`. A block is 64 frames, which is 1.33 ms at 48,046.875 Hz. That is arithmetic from the clock plan, not a measurement, and the code says so too. `b.Seq` counts blocks, and a jump of more than one means blocks were skipped.

The level report uses the same shift: `i2sloop.Meter` takes `int32(word) >> 8` for every sample and reports the rms and peak of each channel in dBFS relative to 24-bit full scale, with no weighting, over about a second. An empty window is minus infinity.

The port keeps counters for the input: `RXBad` counts blocks whose received words had bits set in the low byte, `RXStall` counts overruns, where the receive FIFO was full when a word came, and `SkewOdd` counts runs of blocks with left and right swapped. The example prints all three.

## Pitfalls

- **Format mismatch.** The program declares the format and the board's FMT pads must match.
- **MCLK is yours to supply.** The chip is a slave in this setup, and it needs SCKI from the RP2040.
- **24 bits in 32.** Take the top 24 and sign-extend them; the low byte is not data.
- **The sample rate is not 48,000.** See above.
- **LRCK is the pin after BCK.** One side-set instruction drives both, so there is no choice.
- **Left-justified is not I2S.** In left-justified, LRCK high is the left word; low is left only in the I2S format.

## What the board showed

The numbers in this section come from the logs of runs on my pedal board, an RP2040-Zero at 196.8 MHz with the PCM1802 in and a PCM5102A out. They are not all from the commit above.

- **A 10-minute pass-through** of a source of mine: 603 lines, and in every line the counters `mismatch`, `skips`, `drops`, `rxbad`, `txstall`, `rxstall`, `busy` and `lrel` were 0. That run was at an earlier commit, on a branch that is not an ancestor of main. Main carries the same work under other hashes. After the later DMA refactor, the digital loop, where the words sent were bit-identical to the words received, was checked again, and so were 120-second analog runs, with all counters 0. There is no new 10-minute pass-through on the current commit.
- **The input noise floor with the output not reaching the input:** left −96.7 dBFS rms (median), right −81.5. The right channel is about 15 dB higher. I do not know why. The explanation that it is pickup on the converter side is an inference, not something I isolated with a measurement.
- Those floors are the unweighted rms of the 24-bit words on an unterminated input. They are not the chip's signal-to-noise ratio: the datasheet quotes 103 to 105 dB under other conditions, A-weighted. Do not subtract one from the other.

What I have not measured: the latency of the input, the jitter and the THD+N of the real input path. The latency values in my loop logs were noise hits, not measurements. The code's own comment says a pass-through takes about two blocks, which is a statement, not a measurement.

## And on the ESP32-S3

The ESP32-S3 port in EasyRobot, `esp32i2s`, implements the same `i2s.Port` interface over TinyGo's `machine.I2S0`. It has no runnable example for the input side. `drivers/esp-i2spass` builds, with `tinygo build -target=esp32s3-generic`, but as written it does not configure: it declares the PCM1802 left-justified and the PCM5102A in the I2S format, and `esp32i2s.Port.Configure` refuses mixed formats, because TinyGo's I2S has one standard for both directions. On the host the refusal reads `esp32i2s: receive format left-justified and transmit format I2S`. Its README says it has not run on a board yet, and I have no evidence that any ESP32 I2S input ran on a board. So I do not present an ESP32-S3 example here.

Two more things about TinyGo's I2S on the ESP32-S3 that matter for input: it rejects the 24-bit data format and takes only 16-bit and 32-bit slots, `I2SStandardLSB` silently behaves as MSB, and an overrun drops samples without telling you.

## Build it yourself

I built `i2spass` from a clean checkout of the commit above with TinyGo 0.43.0: exit 0, a 173,056-byte UF2 with the MD5 `032e1cd8203b6f573c312a186926b560`.

```sh
git clone \
https://github.com/itohio/EasyRobot
cd EasyRobot
git checkout \
83bb5b27f17eaa4dcec161525473b37a3385a903
tinygo build \
  -target=waveshare-rp2040-zero \
  -o i2spass.uf2 \
  ./drivers/i2spass
```

The host tests of the dma, i2s, pio, esp32i2s and pcm1802 packages pass at this commit. They run the PIO program on a small interpreter of the instructions it uses, not on silicon.

```sh
go test -count=1 \
  ./x/devices/dma \
  ./x/devices/i2s \
  ./x/devices/pio \
  ./x/devices/esp32i2s \
  ./x/devices/pcm1802
```

## What is next

The output side has its own story, and I will write it separately. The code is in [EasyRobot](https://github.com/itohio/EasyRobot), and the pedal that uses all of this is in the [lofi noise pedal post](/blog/lofi-noise-pedal/).
