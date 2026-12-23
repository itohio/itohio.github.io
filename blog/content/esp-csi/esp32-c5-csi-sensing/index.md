---
title: "Life Signs Detected: Breathing from ESP32 WiFi CSI"
date: 2026-10-21
description: "Star Trek's tricorder reads life signs. An ESP32 can read breathing from WiFi CSI. Why it works, my ESP-IDF code, the TinyGo path and a two-antenna idea."
draft: false
toc: true
categories:
  - Hardware
  - WiFi Sensing
tags:
  - esp32-c5
  - csi
  - wifi-sensing
  - presence-detection
  - breathing-detection
  - tinygo
  - lhcp
  - rhcp
keywords: ["ESP32 CSI", "WiFi CSI breathing detection", "ESP32-C5 CSI", "WiFi sensing TinyGo", "life signs detection with WiFi"]
---

"Life signs detected." That line runs through popular and not-so-popular science fiction, and it fascinates me. In Star Trek the [tricorder](https://en.wikipedia.org/wiki/Tricorder) is the best-known case: a hand-held device that makes detailed examinations of living things, and a medical version that collects bodily information about a patient. Someone points it at a room, and it knows who is in there and whether they are breathing.

For me that is less fiction than it sounds. As a physics student I sat through a stretch where the quantum mechanics course, the part about lasers, crossed over with biology. We learned that light can trigger behaviour: neurons are given the gene of a light-sensitive protein, channelrhodopsin from green algae, and a pulse of light switches them on or off, which is [optogenetics](https://pmc.ncbi.nlm.nih.gov/articles/PMC4756725). Then the glowing proteins came in. The [green fluorescent protein](https://www.nobelprize.org/prizes/chemistry/2008/press-release/) was first seen in a jellyfish, and sensors built on that kind of protein, the [GCaMP family](https://pmc.ncbi.nlm.nih.gov/articles/PMC5557009), let you watch neurons fire by the light they give off. There was [confocal microscopy](https://www.microscopyu.com/techniques/confocal/introductory-confocal-concepts), which images one thin slice of a specimen at a time, and a technique whose name I had to look up: [optical coherence tomography](https://pmc.ncbi.nlm.nih.gov/articles/PMC5418377), which works like an ultrasound scanner but measures the echo delay of light.

So a real tricorder does not sound far-fetched. What we have not found is how to shape the light the right way, or how to read the [light our bodies emit](https://pmc.ncbi.nlm.nih.gov/articles/PMC10899412) and pull it out of the background noise. Even healing with light was on the syllabus, and [photobiomodulation](https://pmc.ncbi.nlm.nih.gov/articles/PMC5215870) is the review for it: light applied to promote tissue repair, reduce inflammation and relieve pain, with the mechanism still being worked out. I learned the fundamentals of life-signs sensing at the university, so what is fiction for a sci-fi viewer is closer to science for me, despite all the strange words.

I also have a drawer of ESP32 boards. I wanted to see how close the drawer gets.

## Life signs with radio

The physics is old. A person who breathes moves their chest by millimetres, and that motion changes a radio reflection. MIT's [Vital-Radio](https://people.csail.mit.edu/fadel/papers/vitalradio-paper.pdf) described it in 2015 this way: when the chest expands it comes closer to the antenna and the signal comes back sooner, and when it contracts the signal takes longer. The system tracked breathing and heart rate without touching the person, from 8 meters away and from another room.

Chips for this have existed for years. They were special chips:

- Infineon's [BGT60TR13C](https://www.infineon.com/cms/en/product/sensor/radar-sensors/radar-sensors-for-iot/60ghz-radar/bgt60tr13c/) is a 60 GHz radar sensor whose listed applications include heart monitoring, sleeping monitoring and elderly monitoring.
- Texas Instruments' [IWR6843](https://www.ti.com/product/IWR6843) is a 60 GHz mmWave radar sensor for motion and fall detection, and TI's analog design journal has an article on building a contactless vital-signs sensor with mmWave.
- Acconeer's [pulsed coherent radars](https://www.acconeer.com/products/) sense distance, presence and micro-motion.

What changed is that a hobby board now gives access to the WiFi radio in a way that lets me measure the same reflections. The ESP32 hands over the channel estimate of every packet it receives, and a body that breathes in the path of those packets leaves its mark on that estimate. Researchers showed in 2015 that [off-the-shelf WiFi can track breathing and heart rate during sleep](https://www.winlab.rutgers.edu/~yychen/papers/Tracking%20Vital%20Signs%20During%20Sleep%20Leveraging%20Off-the-shelf%20WiFi.pdf). The ESP32 puts that experiment on my desk.

So, life signs, detected with the WiFi radio of a hobby board. Star Trek was right all along. Most of its tech is possible. It is not attainable yet because it has lacked proper focus and resources.

## How CSI works on the ESP32

WiFi sends data on many narrow carriers at once (OFDM subcarriers). The receiver has to know how each carrier was changed on the way, or it could not decode anything, so it estimates it from training symbols at the start of every packet. That estimate is the channel state information, CSI. [Espressif's documentation](https://docs.espressif.com/projects/esp-idf/en/v5.5.1/esp32c5/api-guides/wifi.html) describes it for the ESP32-C5 as the channel frequency responses of the subcarriers, estimated when packets arrive from a transmitter, each stored as two signed bytes, the imaginary part first and the real part second. A callback delivers them with the packet's RSSI (its received signal strength), noise floor and timestamp.

In symbols, the channel at subcarrier $k$ is a sum over the paths the signal takes:

$$H(f_k) = \sum_i a_i \, e^{-j 2\pi f_k \tau_i}$$

Here $f_k = f_c + k\,\Delta f$ is the frequency of subcarrier $k$ and $f_c$ is the carrier. Path $i$ arrives with strength $a_i$ after a delay $\tau_i = d_i / c$, its length $d_i$ divided by the speed of light. My boards send HT20 frames, a 20 MHz channel with 64 subcarriers, so $\Delta f = 20\,\text{MHz} / 64 = 312.5$ kHz ([the subcarrier table](https://docs.espressif.com/projects/esp-idf/en/v5.5.1/esp32c5/api-guides/wifi.html), [`SENSE_USE_HT40 0`](https://github.com/itohio/xpol-csi/blob/86cbc1ddaa37cdd97ed3e778867ec442a47e1e52/src/config.h#L28)). The firmware keeps [16 of them per link](https://github.com/itohio/xpol-csi/blob/86cbc1ddaa37cdd97ed3e778867ec442a47e1e52/src/config.h#L62).

<div><a href="multipath.svg"><img src="multipath.svg" width="620" height="400" loading="lazy" title="Diagram: the paths between two boards, and the one a breathing chest changes. Tap for full size." alt="Diagram of two boards, TX on the left and RX on the right. A dashed grey line joins them directly. A grey line bounces off a wall at the top. An orange line bounces off a person in the middle. A dashed outline of the chest shows it moving a small distance, delta d, which lengthens the orange path."></a></div>

Two numbers per subcarrier is a lot of information. A body in the room changes how the signal bounces, so the numbers change. People walking change them a lot. Breathing changes them a little: the [esp-csi](https://github.com/espressif/esp-csi) project says CSI is sensitive enough to sense subtle actions in a static environment, such as breathing and chewing.

The size of the effect is arithmetic. The chest moves by $\delta$, and a reflection travels there and back, so the path changes by $\Delta d = 2\delta$ and that path's phase turns by

$$\Delta\varphi = \frac{2\pi\,\Delta d}{\lambda} = \frac{4\pi\,\delta}{\lambda}$$

At 5 GHz the wavelength $\lambda$ is 60 mm, so a 5 mm chest movement changes the path by 10 mm, about a sixth of a wavelength or 60 degrees of phase. At 2.4 GHz the wavelength is 125 mm and the same movement gives about 29 degrees. My firmware senses on 5 GHz ([`SENSE_BAND_5G`](https://github.com/itohio/xpol-csi/blob/86cbc1ddaa37cdd97ed3e778867ec442a47e1e52/src/config.h#L27)), and my recordings are on channels 44 and 153, 5.22 and 5.765 GHz, where the same 5 mm is 63 and 69 degrees ([STATE.md](https://github.com/itohio/xpol-csi/blob/86cbc1ddaa37cdd97ed3e778867ec442a47e1e52/STATE.md#L16)). That is why 5 GHz helps, and the C5 has 5 GHz WiFi 6.

I use amplitude, not phase. The two boards have separate crystals, so the phase between them drifts and is not usable, while the amplitude of each subcarrier follows the body. Each subcarrier is also affected differently, because each has a different wavelength and a different multipath (the signal reaches the receiver along several bounced paths): some move a lot with breathing and some barely. The paper above picks the subcarriers whose amplitude varies the most and filters the series to the breathing band. That is also the shape of my detector.

A breath is slow. My firmware looks for breathing between [0.12 and 0.70 Hz](https://github.com/itohio/xpol-csi/blob/86cbc1ddaa37cdd97ed3e778867ec442a47e1e52/src/config.h#L70-L71), 7 to 42 breaths a minute, and for the heartbeat between [0.75 and 2.5 Hz](https://github.com/itohio/xpol-csi/blob/86cbc1ddaa37cdd97ed3e778867ec442a47e1e52/src/config.h#L76-L77), 45 to 150 beats a minute. The sleep paper above takes 10 to 37 breaths a minute for breathing, which is 0.17 to 0.62 Hz, and 60 to 80 beats a minute, 1 to 1.33 Hz, for the resting heart. Each board hears the other's frames at [100 Hz](https://github.com/itohio/xpol-csi/blob/86cbc1ddaa37cdd97ed3e778867ec442a47e1e52/src/config.h#L39) and the firmware [averages the frames of every 50 ms slot](https://github.com/itohio/xpol-csi/blob/86cbc1ddaa37cdd97ed3e778867ec442a47e1e52/src/dsp.cpp#L151-L154) onto a [20 Hz grid](https://github.com/itohio/xpol-csi/blob/86cbc1ddaa37cdd97ed3e778867ec442a47e1e52/src/config.h#L67). The Nyquist limit of that grid is 10 Hz, four times the top of the heart band, and the five or so frames behind each point are what the averaging works on.

<div><a href="phase-time.svg"><img src="phase-time.svg" width="620" height="360" loading="lazy" title="Diagram: the phase of one subcarrier while someone breathes, 15 breaths a minute. Illustrative, not a recording. Tap for full size." alt="Plot of phase in degrees against time over 20 seconds. A smooth wave with five cycles swings 30 degrees above and below zero, 60 degrees peak to peak, which a 5 millimetre chest movement gives at 5 GHz. The drawing is illustrative, not a recording."></a></div>

> Preview note, removed before publishing: photo slot 1 of 6. A screenshot of the CSI traces, the subcarrier plot, from the leader's web app.

## CSI in C++ on ESP-IDF

My code is [xpol-csi](https://github.com/itohio/xpol-csi/tree/86cbc1ddaa37cdd97ed3e778867ec442a47e1e52): ESP-IDF C++ built with PlatformIO, for two Seeed Studio XIAO ESP32-C5 boards.

Both boards illuminate the room with ESP-NOW (Espressif's connectionless protocol) broadcast frames at 100 Hz, on one channel the leader picks at boot, and each senses the other's frames. The CSI path is five calls: [turn on promiscuous mode, register the promiscuous callback, set the CSI config, register the CSI callback and enable CSI](https://github.com/itohio/xpol-csi/blob/86cbc1ddaa37cdd97ed3e778867ec442a47e1e52/src/radio.cpp#L408-L413). Promiscuous mode means the radio passes up every frame it hears, not only those addressed to the board. The [callback](https://github.com/itohio/xpol-csi/blob/86cbc1ddaa37cdd97ed3e778867ec442a47e1e52/src/radio.cpp#L169-L211) runs in the WiFi task, so it only drops bad frames and copies the subcarriers into a ring buffer. A consumer task reads the ring, keeps the amplitude of 16 selected subcarriers and runs the filters. The [DSP section](https://github.com/itohio/xpol-csi/blob/86cbc1ddaa37cdd97ed3e778867ec442a47e1e52/README.md#dsp) of the README describes them: a motion detector and a breathing detector that look for a line in the breathing band.

The boards decide on their own which one is the leader and which is the follower. The leader hosts a web app over its own access point and shows the data in real time: the breathing trace, the spectrograms and the CSI subcarriers.

> Preview note, removed before publishing: photo slot 2 of 6. A screenshot of the web app showing the breathing trace.

> Preview note, removed before publishing: photo slot 3 of 6. A screenshot of a spectrogram.

One thing in this code needs care. A board whose WiFi station (the client side) is associated to a home router gets a frozen CSI buffer within 40 to 120 seconds of power-on: valid frames, byte-for-byte identical values, and only a power cut clears it. So the firmware has one network mode per build: `step4_*` runs its own access point and is the one for sensing, and `debug_*` joins the router and is not.

## From C++ to TinyGo

TinyGo is Go for tiny spaces, and that is where I want this code. TinyGo's WiFi package for the ESP chips is [espradio](https://github.com/tinygo-org/espradio). It has no CSI API, but the CSI code is already there: Espressif's precompiled WiFi libraries (blobs), which espradio links for the ESP32, C3, S3, C5 and C6, contain `esp_wifi_set_csi` and its friends. Espradio's init sets [`csi_enable = 0`](https://github.com/tinygo-org/espradio/blob/d9a7d2abc8b0c3caf0ec5b455ef05917c052fcfc/radio.c#L238), and nothing in espradio registers a CSI callback.

What is missing is glue, and it is small: switch CSI on at init, pass a config, and copy each callback's subcarriers into a ring buffer that Go can read. Rust's [esp-radio](https://github.com/esp-rs/esp-hal/blob/main/esp-radio/src/wifi/csi.rs) did the same on the same blobs. The C5 is the other half: TinyGo's development branch has a [XIAO ESP32-C5 target](https://github.com/tinygo-org/tinygo/blob/dev/targets/xiao-esp32c5.json), and espradio builds WiFi for it.

I am experimenting with that glue, and the aim is to merge it into espradio upstream, so that "CSI in TinyGo" is a package anyone can import. The C++ firmware stays the reference for what the Go version has to match.

> Preview note, removed before publishing: place the first CSI-in-TinyGo result here, if it lands before this post goes live. Until then the section stays as written.

## The two-antenna idea

Motion is predominantly a reflection, and the direct signal between the two boards is the thing that spoils the measurement. So the idea: put an antenna null (the direction where an antenna radiates almost nothing) in the null of another antenna, and use opposing polarizations, a left-hand circularly polarized antenna (LHCP) on one board and a right-hand one (RHCP) on the other. My assumption is that a reflection flips the handedness, so the opposite-handed antenna should prefer reflected energy over the direct path. The two boards are soldered side by side and share UART and power.

It slightly flopped. Even with the nulls aligned and the polarizations opposed, the immediate reflection off the environment still overwhelms the analog-to-digital converter (ADC) on the second board.

The numbers are in the [experiment notes](https://github.com/itohio/xpol-csi/blob/86cbc1ddaa37cdd97ed3e778867ec442a47e1e52/STATE.md). The first antenna, after I aligned it by flexing its box, [put 31 to 35 dB between the boards](https://github.com/itohio/xpol-csi/blob/86cbc1ddaa37cdd97ed3e778867ec442a47e1e52/STATE.md#L92), and I could see myself move in the CSI traces. The reworked antenna [gives 20 to 22 dB](https://github.com/itohio/xpol-csi/blob/86cbc1ddaa37cdd97ed3e778867ec442a47e1e52/STATE.md#L93), logged at both 2 and 14 dBm of transmit power. At 14 dBm, which is where [the firmware sets the boards](https://github.com/itohio/xpol-csi/blob/86cbc1ddaa37cdd97ed3e778867ec442a47e1e52/src/config.h#L42), the receivers [saw -8 and -6 dBm](https://github.com/itohio/xpol-csi/blob/86cbc1ddaa37cdd97ed3e778867ec442a47e1e52/STATE.md#L67-L69) with their gain at the lowest step, which is the 14 dBm minus the 22 and 20 dB. The CSI comes out as 8-bit numbers with a mean amplitude of 27.5 and a frame-to-frame fluctuation of 0.7, about 32 dB below the mean ($20\log_{10}(27.5/0.7) \approx 32$). A breathing reflection has to stand out of that.

<div><a href="two-antenna.svg"><img src="two-antenna.svg" width="620" height="420" loading="lazy" title="Diagram: opposite-handed antennas with their nulls aligned and an absorber between them. The reflection off the room still reaches the second board. Tap for full size." alt="Diagram of two boards side by side. The left antenna is left-hand circularly polarized, the right one right-hand, with their nulls aligned along a dotted line between them and a hatched absorber in the gap. An orange line goes from the left antenna up to a wall and down to the right antenna: the reflection off the room still reaches the second board's converter."></a></div>

I did get a rather good signal-to-noise ratio by moving the antennas by hand. Moving them puts an absorber into the immediate path, or slightly detunes the antennas. Their tuning is the open question, and my tinySA spectrum analyser can show it. I wanted a proof of concept in one or two evenings, and it slightly worked.

> Preview note, removed before publishing: photo slot 4 of 6. The proof of concept: both C5 boards soldered side by side, with the UART and power wires visible.

> Preview note, removed before publishing: photo slot 5 of 6. The two antennas, one LHCP and one RHCP, in place on the boards.

> Preview note, removed before publishing: photo slot 6 of 6. The separator with the foam absorber between the two antennas.

## Where things stand

The boards run filters for presence, motion and breathing, and a person moving near them is detected. No sleep session showed a breathing line, and what looks like breathing in the spectrograms can be noise. The two-antenna idea is the open part, and the router freeze has its trigger. The core is CSI and getting it into TinyGo, and it started as a fascination with Star Trek and its life signs.

Some of the next CSI experiments have a lot to do with FPV.
