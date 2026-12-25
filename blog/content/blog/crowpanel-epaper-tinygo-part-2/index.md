---
title: "How e-paper works, and how I drive it from TinyGo, part 2: cleaning, the fast refresh and the code"
date: 2026-12-25T18:02:00+02:00
draft: false
slug: crowpanel-epaper-tinygo-part-2
description: "A fast or partial refresh does not move every particle all the way: some stop in intermediate states, and after repeated partial refreshes the error accumulates and shows as ghosting."
thumbnail: "thumbnail.png"
codeMaxLines: 20
author: admin
categories:
 - Technology
 - Hardware
tags:
 - TinyGo
 - ESP32-S3
 - E-paper
 - Display
 - CrowPanel
 - UC8179
 - EasyRobot
---

*[← Part 1: how e-paper works](/blog/crowpanel-epaper-tinygo/) · Part 2 of 3 · [Part 3: measuring, fast modes and four greys →](/blog/crowpanel-epaper-tinygo-part-3/)*

This is part 2 of the e-paper post; part 1 explains how e-paper pixels, waveforms and greys work.

## Why the screen needs cleaning

A fast or partial refresh does not move every particle all the way: some stop in intermediate states, and after repeated partial refreshes the error accumulates and shows as ghosting, while a full refresh returns the particles to the two endpoints ([Waveshare e-paper tutorial](https://docs.waveshare.com/ESP32-Peripheral-Tutorials/Display/E-Paper)). There are two more reasons, both from the papers, the second from a [Philips patent application](https://patents.google.com/patent/US20070146561A1/en). A particle that has sat in one place for a long time moves less readily than the rest, and resetting to black and clearing to white wakes it up. And the charge that collects on the layers between the electrodes depends on the history of the voltages, so the grey you get depends on what was there before.

<div><a href="epaper-ghost.svg"><img src="epaper-ghost.svg" width="1100" height="700" loading="lazy" title="Animation: a short update leaves a ghost, a full clean removes it. Tap for full size." alt="Animation of one pixel under an old black mark next to a small page. A short update moves most particles to an end, but a few hang part way in the fluid and a faint grey shows. More short updates leave more of them hanging. A full clean puts every particle at an end and the grey is gone."></a></div>

There is a bookkeeping reason too. In a classic waveform the time at positive voltage must equal the time at negative voltage along each path, or charge builds up in the back plane and the display can be damaged. The vendor's full tables that my code carries are built that way. My own four-grey and fast tables are not: they drive toward black and then hold, and I do not know what that costs over the life of the panel.

This is also why a full refresh flashes. The stages that wake the particles, reset to black then clear to white, are the ones a viewer sees as the screen going black and white before the picture appears. Waveshare calls it full-screen flashing. In my code a full refresh is the vendor table above played over an all-white old plane: every pixel runs its long drive, hold and reverse sequence, about 50 frames and 1151 ms of BUSY time.

<div><a href="epaper-clean.svg"><img src="epaper-clean.svg" width="1100" height="840" loading="lazy" title="Animation: a full clean, slowed down. Tap for full size." alt="Animation of two pixels in a full clean, slowed down. Each is driven toward the other colour for 20 frames, held for 10 frames with no drive and driven back for 20 frames, with the drive chart under each capsule. Both flash and end where they started."></a></div>

The four-grey refresh needs the clean for one more reason. Its tables only drive toward black from white, so starting from whatever happens to be on the glass the entry would ghost the scene before it, and a second refresh over the picture would dose every grey pixel twice. So the grey path first runs a full refresh to white, which cost 1145 ms in the demo, and then the 634 ms grey refresh. When a clean comes back is a policy. My firmware runs the full body again after 4 partial updates; Waveshare gives 5 to 10, or once an hour, as a common practice and not a rule of the chip.

## How the refresh gets fast

The way to fast is to skip the stages that exist for cleaning. [E Ink's own manual for a 13.3-inch kit](https://shopkits.eink.com/en/download/0223011714bb676200/User%20Manual%20-%2013.3%27%27ePaper%20Display%20%28VB3300-NCB%29.pdf) shows it: it lists a waveform that does not flash and updates only the pixels that changed, driving each of them to black or white and nothing in between, for pen input and fast menu updates. E Ink's own FAQ says an update can take as little as 120 ms for the whole display, that because the ink holds its image only the regions that change need updating, and that current production modules do not support video rate updates.

The cost is the one the 1998 paper plotted. A shorter waveform cannot move every particle to an endpoint, so some are left behind, and that is ghosting. Frontiers makes the same point from the other side: in a classic waveform most of the time goes into the reset and clear stages, which is what faster designs shorten, and some give up the DC balance rule to do it.

My driver takes the same three steps. First, the common update has no reset stage and no whole-screen clear: a pixel is driven only when its bit changed, and one that stays white or black gets nothing. Second, the drive is short: 3 frames toward black, and 12 frames of clearing toward white for the pixels that a mark leaves. 3 frames of clearing left traces 12 to 16 grey levels under the page and 6 frames left 5 to 8, which is why the default is 12. Third, the controller keeps the old and the new plane in its own RAM, so a changed box can be rewritten through a partial window without a frame buffer in the microcontroller.

On the board a 3-frame step holds BUSY low for 103 ms and a 9-frame step for 222 ms, against 1151 ms for a full refresh: about eleven times faster on BUSY time for the step.

## How the TinyGo code does it

Now the code, in the order of that story. Everything below is in `x/devices/epd/uc8179` and the firmware in `drivers/panel`.

| Concept | Where it lives |
|---|---|
| Two planes, old and new | `Device` writes the old plane to `0x10` and the new to `0x13` |
| Tables from registers | `Panel: 0x3F`, five 42-byte tables sent on `0x20` to `0x24` |
| A full clean | the vendor tables, an all-white old plane, auto power-on and refresh |
| A fast step | `FastUpdater`: a short black drive and a 12-frame clearing drive |
| Only the changed box | `UpdateChanged` and the partial window |
| Four greys | `GreyTables` and `Boot.FourGrey`, after a full clean |

<div><a href="grey-planes.svg"><img src="grey-planes.svg" width="1100" height="470" loading="lazy" title="Diagram: a four-grey refresh, from the image to the controller. Tap for full size." alt="Diagram of a four-grey refresh. A grey image with two bits a pixel is sent as an old plane and a new plane. The controller reads the pair of bits of each pixel, picks one of four tables, and one full refresh plays them. One refresh takes 634 ms."></a></div>

## The panel and the wiring

The panel is 400 by 300, so a row is 50 bytes and one plane is 15,000 bytes. The controller sits on SPI: SCK on GPIO12, MOSI on 11, CS on 45, D/C on 46, RES on 47, BUSY on 48 (high means busy) and the panel's power on 7. The SPI clock is 4 MHz; the controller's datasheet allows 10 MHz, and `SetSPIHz` refuses anything above it.

Part 3 measures the refresh, covers fast modes and four greys, and builds it.

*[← Part 1: how e-paper works](/blog/crowpanel-epaper-tinygo/) · Part 2 of 3 · [Part 3: measuring, fast modes and four greys →](/blog/crowpanel-epaper-tinygo-part-3/)*
