---
title: "Lofi noise pedal in TinyGo, part 3: Wow and flutter"
date: 2026-12-25T18:03:00+02:00
draft: false
slug: lofi-noise-pedal-part-3
description: "On a real record or tape the speed is never quite steady."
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

*[← Part 2: How the noise is made to The low-pass filter](/blog/lofi-noise-pedal-part-2/) · Part 3 of 4 · [Part 4: The screen and the controls to What is next →](/blog/lofi-noise-pedal-part-4/)*

This is part 3 of the lofi pedal post; part 2 covers the noise and the low-pass filter.

## Wow and flutter

On a real record or tape the speed is never quite steady. A slow drift of the speed, under about 6 Hz, is called wow. A fast one, above that, is flutter. Speed is pitch, so a note that should hold wavers a little in pitch. The 6 Hz split is from Metzler's Audio Measurement Handbook. A part that turns n times a second makes a speed wobble at n Hz, so a cassette capstan, 0.6 cm round at 4.76 cm/s, turns 7.9 times a second and flutters at about 8 Hz.

The warp above moves the noise. Wow and flutter move your own signal, and only while MODULATION is ON and the footswitch is not in bypass. They are three rows in the MODULATION list, next to ON/OFF, DEPTH and MODE. With all three at 0 the stage returns before it touches a sample, so, once the stage has ramped out (within about a block after the last one goes to 0), the signal is bit for bit what it was.

<div>
<a href="wow.svg"><img src="wow.svg" width="1100" height="580" loading="lazy" title="The delay line behind wow and flutter. Tap for full size." alt="A delay line of 512 samples per channel: your signal is written at the write point, read back at a read point a delay d behind it, and the read point is moved by the sum of a slow wow wave and a fixed 8 Hz flutter wave; the AMP gain then dips with the slow wave and the signal goes on to the effects"></a>
</div>

**How the pitch is made.** The signal is written into a delay line, a ring of 512 samples per channel, 10.7 ms. It is read back a short delay behind the write point, and the delay is moved. A read point that moves away from the write point plays the signal a little slower and lowers the pitch, and one that moves closer raises it. The delay is the centre plus the wow plus the flutter, and the centre is the two swings plus two samples, so the read point never gets closer than two samples to the write point. A new delay is worked out once per 64-frame block, and the delay moves in a straight line to it over the block. The sample at the read point is a straight-line mix of the two samples on either side of it. Left and right use the same delay.

**Wow follows the record.** The slow wave is the warp's wave: a cosine of MODE times the record's turn, at the speed of the scratch, 33⅓, 45 or 78 rpm. So the wow comes MODE times a turn: 0.56 Hz at 33⅓ rpm and MODE 1, 4.4 Hz at MODE 8. The flutter has a clock of its own at a fixed 8 Hz, and ignores the rpm and the MODE.

**PITCH** is the peak speed change, in 11 settings, 0 to 10, from 0 to 1.6 percent: 0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.55, 0.75, 1.1 and 1.6. A speed change of 1 percent is 17 cents, so the top step swings the pitch about 27 cents either way, a quarter of a semitone. The screen says 0 CLEAN at one end and 1.6 TIRED at the other. The first settings are small on purpose. Moore, Mariathasan and Sek (2019, Trends in Hearing 23) measured how small a pitch wobble young listeners with normal hearing can just detect: 2.3 Hz on a 1 kHz tone wobbling at 2 Hz, which is 0.23 percent. I put the first settings under that, the middle settings at a working cassette deck, 0.1 to 0.3 percent (from the lo-fi tape guide at tunaryinstruments.com), and the top at a tired one. I have not checked those deck figures against their sources. The size of the swing in samples depends on the MODE: at 33⅓ rpm and MODE 1, the top step moves the read point 220 samples either way, 4.6 ms, and a higher MODE shrinks that, so the same percent of speed is heard at any MODE.

**AMP** is a dip in the level that follows the same slow wave: 0 dB at the top of the wave, the whole dip at the bottom, never louder than with AMP off. It has 11 settings, from 0 to 12 dB: 0, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 10 and 12. The screen shows it as −1.5 DB and so on, from 0 CLEAN to 12 DEEP. The gain moves smoothly across each block. AMP uses no delay line: with PITCH and FLUTTER at 0 the signal is not delayed at all.

**FLUTTER** is the peak speed change of the 8 Hz wave, in 11 settings from 0 to 0.6 percent: 0, 0.03, 0.06, 0.09, 0.12, 0.16, 0.2, 0.26, 0.34, 0.45 and 0.6. The top step is about 10 cents. The screen title says FLUTTER 8 HZ and the ends are 0 CLEAN and 0.6 WORN. It goes into the same delay as the wow, so the read point makes both movements at once.

**What it costs in time.** While PITCH or FLUTTER is on, the sound comes out a little later than it went in, by the centre of the delay. At 33⅓ rpm and MODE 1 that is 228 samples, 4.7 ms, at the top of both, and 8 samples, 0.16 ms, with only FLUTTER at its top. With only AMP there is no delay. All this is arithmetic from the constants, not a measurement.

**Starting and stopping.** When wow starts, the delay starts at 0, which is your input unchanged, and the delayed signal is at its full share from the start. The delay then moves out to where the wave is, and a knob turn moves it the same way: by at most two samples per block, so it glides instead of clicking. Only stopping fades: the delayed share fades out over a block. The three depths and the rest of MODULATION are saved with the other settings.

<div>
<a href="oled-wow.png"><img src="oled-wow.png" width="2112" height="272" loading="lazy" title="The MODULATION list and the PITCH, AMP and FLUTTER screens. Tap for full size." alt="Four screens of the pedal drawn by its own screen code: the MODULATION list with PITCH 0.3 percent, AMP minus 1.5 dB and FLUTTER 0.12 percent, then the PITCH, AMP and FLUTTER screens, each with a dial, the value, and its two ends"></a>
</div>

Part 4 is the screen, the controls and the build.

*[← Part 2: How the noise is made to The low-pass filter](/blog/lofi-noise-pedal-part-2/) · Part 3 of 4 · [Part 4: The screen and the controls to What is next →](/blog/lofi-noise-pedal-part-4/)*
