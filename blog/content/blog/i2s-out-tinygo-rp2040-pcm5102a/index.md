---
title: "I2S out with TinyGo: a PCM5102A on an RP2040"
date: 2026-12-18T02:50:00+02:00
draft: false
slug: i2s-out-tinygo-rp2040-pcm5102a
description: "Sending audio to a PCM5102A DAC over I2S in TinyGo on an RP2040: one PIO state machine makes the clocks and data, DMA feeds it, and a waveform shows the frame."
thumbnail: "thumbnail.png"
codeMaxLines: 30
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
 - PCM5102A
 - EasyRobot
---

This is the output half of my [lofi noise pedal](/blog/lofi-noise-pedal/): how an RP2040 sends audio to a PCM5102A DAC over I2S in TinyGo. The code is the I2S device in [EasyRobot](https://github.com/itohio/EasyRobot): one PIO state machine makes the clocks and shifts the data out, and DMA keeps its FIFO full. The example is `drivers/i2sloop`, [in the repository](https://github.com/itohio/EasyRobot/tree/83bb5b27f17eaa4dcec161525473b37a3385a903/drivers/i2sloop). It sends two sine tones through the DAC, L at 1,000.98 Hz and R at 2,001.95 Hz, both at -6 dBFS, and prints a report once a second. It is a test instrument with capture buffers and an analysis, 243 lines, not a minimal DAC example, so I show only its output parts.

<div><a href="frame.svg"><img src="frame.svg" width="1100" height="470" loading="lazy" title="Diagram: one frame sent to the PCM5102A. Tap for full size." alt="Diagram of one I2S frame sent by the RP2040 to the PCM5102A, drawn from the code and the datasheet. The word clock is low for the left word and high for the right, the data and the word clock change together on the falling edge of the bit clock, and each word is 24 data bits and 8 zero bits."></a></div>

*Diagram: one frame as the PIO program makes it. Drawn from the code and the datasheet, not a capture. Tap for full size.*

## One state machine does it all

The RP2040 is the master. PIO0 state machine 0 drives BCK and LRCK with a side-set, on two consecutive pins so that LRCK is always the pin after BCK, and shifts each transmit word out on the data pin with `out pins, 1`. The same program also reads the receive pin, so an output-only program still runs the receive path. Because of that, `Configure` refuses unless both a receive and a transmit line were declared, even if you only want output.

The DMA moves a block of words from RAM into the transmit FIFO of that state machine. Two channels, 0 and 1, work in turn, and nothing is copied by the CPU: the buffer you write is the DMA's own.

<div><a href="path.svg"><img src="path.svg" width="1100" height="440" loading="lazy" title="Diagram: from a block of samples to the pins. Tap for full size." alt="Diagram of the output path, drawn from the code. A block of 128 words in RAM is moved by two DMA channels into the PIO transmit FIFO, the PIO state machine shifts the words out and makes the bit clock and word clock, and the PCM5102A makes its analog output. One sample becomes a slot word."></a></div>

*Diagram: from a block in RAM to the pins. Drawn from the code, not a capture. Tap for full size.*

## The DAC makes its own master clock

The PCM5102A needs no MCLK wire. With its SCK pin tied low, the chip's PLL locks to BCK, which is 64 times the sample rate, 3.075 MHz here. The datasheet says the PLL starts if BCK and LRCK run correctly for 16 successive LRCK periods with SCK at ground. On my pedal GP14, the MCLK pin, exists only for the ADC.

I run the system clock at 196.8 MHz and the PIO divider at 8, so:

- sample rate **48,046.875 Hz**, 0.098 % above 48 kHz;
- BCK 3,075,000 Hz, a period of 325.2 ns;
- one word 10.407 µs, one frame 20.813 µs, one 64-frame block 1.332 ms.

## The format: I2S, and what the straps must say

The device in EasyRobot, `x/devices/pcm5102a`, tells the port where the chip's data input is and which format it expects, and states the straps the board must match, because the chip has no registers in hardware mode. It owns the data pin and sets nothing in the chip. `Format` zero is `i2s.Philips`, which means the FMT pin low:

| Pin | Level |
|---|---|
| FMT | 0 (I2S) |
| SCK | 0 (PLL from BCK) |
| XSMT | 1 (soft mute released) |
| FLT | 0 (normal latency filter) |
| DEMP | 0 (de-emphasis off) |

The pedal's README says to bridge the module's FMT pad (H4L) to low, which is I2S, but it also says how any particular module's pads are strapped was never confirmed, and I have not confirmed it either. The code sends I2S. If the pad disagrees, the data arrives a bit early or late, which my records describe as a ±6 dB gain error with the sign bit lost.

The first diagram shows the format. LRCK is low for the left word and high for the right. DIN and LRCK change together on the falling edge of BCK, and the first bit of each word comes one BCK after the LRCK edge. A word is 24 data bits, most significant first, followed by 8 zero bits: the low byte of a slot word is zero on transmit. The datasheet's figure draws the 24 bits in the first 24 of the 32 slots.

The datasheet has no table of setup and hold times for BCK, LRCK and DIN, so I cannot tell you where the DAC samples. The usual arrangement, data changing on the falling edge, half a BCK before the rising edge, is what the program gives, and no scope has seen it.

## Writing a block

A sample is a 24-bit two's-complement number in the top 24 bits of a 32-bit slot word: `uint32(sample) << 8`. `i2s.Pack` and `i2s.Join` do this and saturate at plus and minus 2^23. A frame is two words, left then right. The tone table's peak, 4204263, goes out as the word `0x4026E700`.

The example's tones come from `i2sloop.Stimulus.Fill`, in `x/devices/i2sloop/stimulus.go`, lines 62 to 73. It writes the next block of frames, allocates nothing, and is made for the audio core:

```go
func (s *Stimulus) Fill(tx []uint32) {
	for i := 0; i+1 < len(tx); i += 2 {
		l, r := sine1k[s.n%period], sine1k[s.n*2%period]
		if s.Mark && s.n%period == 0 {
			l, s.Mark = markerLevel, false
		}
		tx[i], tx[i+1] = uint32(l)<<8, uint32(r)<<8
		if s.n++; s.n == MarkerPeriod {
			s.n = 0
		}
	}
}
```

The program's part is small: `Take` waits for the next block, you write `b.TX`, and `Release` gives it back. The words are yours until `Release` and no longer. The first block after `Start` is silence, because `Start` clears both transmit buffers, and the example takes the first block and releases it without writing. This is `drivers/i2sloop/main.go`, lines 54 to 70, running on core 1:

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
		done, ok := capture.Block(capReq.Get(), capLat.Get() != 0, b.RX, b.TX)
		port.Release(b)
		if ok {
			capDone.Set(done) // last: the buffers are complete
		}
	}
}
```

`capture.Block` is the measuring part; it calls `Stimulus.Fill` on `b.TX`. A block of 64 frames is 1.33 ms. By the code's own comment the DMA reads the first word of the half you are writing 124 word times after the block in flight completes, which is 1.29 ms at this sample rate. That is derived from the code, not measured. `LateReleases` counts blocks released after the DMA had started on them.

## Setting it up

The setup uses the pins of my pedal: BCK on GP10, LRCK on GP11, the DAC's data on GP12. Lines 173 to 175 and 188 to 208 of `main.go`:

```go
	if err = sysclock.Set(sysclock.MHz196_8); err != nil { // the owner's clock, once, before anything is configured from it: divider 8, 48,046.875 Hz
		fatal("system clock", err)
	}
	// … DMA channels claimed, PIO claimed, i2s.New …
	if port, err = i2s.New(i2s.ClockPins{BCK: 10}, txDMA, rxDMA, progPIO); err != nil {
		fatal("port", err)
	}
	adc, dac, err := declareChips(port) // chips_analog.go; chips_digital.go with -tags digitalloop
	if err != nil {
		fatal("chips", err)
	}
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
	for i := 0; started.Get() == 0; i++ {
		if i == 1500 {
			fatal("core 1", devices.ErrInvalidState)
		}
```

`declareChips` is the only part that differs between the two builds. In the analog loop, the DAC board's output is cabled to the ADC board's input, and the ADC is declared on GP13:

```go
func declareChips(port *i2s.RP2040) (*pcm1802.ADC, *pcm5102a.DAC, error) {
	adc, err := pcm1802.New(port, pcm1802.Config{DOUT: 13, MCLK: 14, Format: i2s.LeftJustified})
	if err != nil {
		return nil, nil, err
	}
	dac, err := pcm5102a.New(port, pcm5102a.Config{DIN: 12})
	return adc, dac, err
}

```

With `-tags digitalloop` there is no converter in the loop. The receive line is declared on the same pin as the transmit line, GP12, in I2S framing, and the port reads back what it sends. This is also the way to satisfy the rule that both lines must be declared when you only want a DAC:

```go
func declareChips(port *i2s.RP2040) (*pcm1802.ADC, *pcm5102a.DAC, error) {
	adc, err := pcm1802.New(port, pcm1802.Config{DOUT: 12, MCLK: 14, Format: i2s.Philips})
	if err != nil {
		return nil, nil, err
	}
	dac, err := pcm5102a.New(port, pcm5102a.Config{DIN: 12})
	return adc, dac, err
}
```

## Pitfalls

- **Declare both lines.** See above. For a DAC with no ADC, put the receive line on the transmit pin or on any free GPIO.
- **The format must match the FMT strap.** The device only states the straps; it cannot set them.
- **XSMT must be high.** A muted DAC is silent with every counter at 0. Many boards tie XSMT with a solder pad, and I have not confirmed it for any particular board.
- **A silent program is silent at the pin.** The DAC mutes itself after 1024 consecutive zero frames, 21.3 ms at this rate, so a test tone must be non-zero. The PLL also needs 16 LRCK periods to lock, and the first block is silence anyway.
- **The sample rate is not 48,000.** Read `SampleRate()` back and use `i2sloop.Tones(port.SampleRate())`, which gives 1,000.98 Hz and 2,001.95 Hz here.
- **The level is a datasheet figure.** Full scale at the DAC is 2.1 Vrms, ground-centred. The datasheet's figures assume a 10 kΩ load, 470 Ω in series and 2.2 nF to ground on each channel; the module's own output network is not known, and no output voltage was ever measured on my pedal. The example's tones are -6 dBFS.

The port keeps counters for the output path: `TXStall` counts blocks in which the state machine stalled on an empty transmit FIFO, which is an underrun; `LateReleases`, `Skips`, `Drops` and `BusyHits` count re-arms that were late or refused; `Hazards()` is their sum; and `SkewOdd` counts runs of blocks where left and right were swapped on the wire. The example prints them once a second.

## What the board showed

These numbers come from logs of runs on my pedal. None of them comes from the example built below: the images are the ones named in each evidence file, and the example is built from the clone further down.

- **The digital loop.** Three captures, 8,192 words each, were bit-identical: the words received were the words sent, delayed by 256 words. The last report of each had `bad=0 skips=0 drops=0 skewodd=0 rxbad=0 busy=0 txstall=0 rxstall=0`, and `late=1 hazards=1`, which is a start-up event of the image and the same on every boot. This proves the words reach the pad in order and the receive path agrees with the transmit path. It does not prove the framing a DAC sees: the same state machine makes the clocks and reads the data, so a one-bit error in the same direction on both sides would pass.
- **The analog loop.** With the DAC cabled to the ADC, a -6 dBFS tone leaves the DAC and arrives at the ADC at -0.26 dBFS, a gain of +5.74 dB. The notes on the pedal predict +5.9 dB from the two datasheets' full-scale figures, quoted when they were written and not re-derived. That image still reported `swap=1`; on a later image the report showed `swap=0`. This cannot give me the DAC's output voltage, because both full scales are datasheet figures, and it cannot give me its distortion, because THD+N here is an estimator dominated by the ADC and the cabling.
- **By ear.** The output sounds clean, with no clicks. That is an ear, not an instrument.

What I have not measured: the output voltage, noise, THD, the BCK frequency (the banner's figure is computed from the clock plan), and the latency of the output. No scope, logic analyser or meter capture of the DAC output exists. Reading the code, a block written during one block plays during the next, so I expect the delay from writing a sample to the pin to be roughly 1.3 to 2.6 ms plus the DAC's own latency of about 0.42 ms; that is arithmetic, not a measurement.

## And on the ESP32-S3

The ESP32-S3 port in EasyRobot, `esp32i2s`, implements the same `i2s.Port` interface over TinyGo's I2S. It is full duplex like the RP2040 port, and the CPU copies every word into TinyGo's ring, where the RP2040 hands out the DMA's own buffers. An underrun on the S3 plays silence, with no error and no counter. A 24-bit sample goes in the top of a 32-bit slot, and TinyGo's I2S takes one standard for both directions.

The example, `drivers/esp-i2spass`, builds, and its configuration is fixed in [a later fix](https://github.com/itohio/EasyRobot/commit/d0824c40467bcdd37712b6a7c8767a50ab4ed964), together with [the change before it](https://github.com/itohio/EasyRobot/commit/1a136e746841b88b54bb886d84cf66b1598b3e8c), which lets the receive and transmit formats differ. It has not run on a board yet. So I do not show an ESP32-S3 example here.

## Build it yourself

I built the example from a clean clone with TinyGo 0.43.0: exit 0 and a 200,704-byte UF2 with the MD5 `8c4849341181cb225b2c863161d994c1`, the same as the image on my pedal. With `-tags digitalloop` it also builds, to a 200,704-byte UF2 with the MD5 `0129c1ac554df975e42f19c29398bb5b`. I built them; I did not flash or run them for this post.

```sh
git clone \
https://github.com/itohio/EasyRobot
cd EasyRobot
git checkout \
83bb5b27f17eaa4dcec161525473b37a3385a903
tinygo build \
  -target=waveshare-rp2040-zero \
  -o i2sloop.uf2 \
  ./drivers/i2sloop
```

The digital loop needs the tag and nothing else:

```sh
tinygo build \
  -target=waveshare-rp2040-zero \
  -tags digitalloop \
  -o i2sloop-dl.uf2 \
  ./drivers/i2sloop
```

The host tests of the i2s, i2sloop, pcm5102a and esp32i2s packages pass in that clone:

```sh
go test -count=1 \
  ./x/devices/i2s \
  ./x/devices/i2sloop \
  ./x/devices/pcm5102a \
  ./x/devices/esp32i2s
```

## What is next

The input half, reading the PCM1802, is its own story: [I2S in with TinyGo: reading a PCM1802 on an RP2040](/blog/i2s-in-tinygo-rp2040-pcm1802/). The code for all of it is in [EasyRobot](https://github.com/itohio/EasyRobot), and the pedal that uses both is the [lofi noise pedal](/blog/lofi-noise-pedal/).
