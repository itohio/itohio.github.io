---
title: "ESP32-C5 CSI jutimas su LHCP ir RHCP antenomis"
date: 2026-10-21
description: "Dvi ESP32-C5 plokštės su LHCP ir RHCP antenomis iš WiFi CSI jaučia judesį, buvimą ir kvėpavimą. Tiesioginis kelias per stiprus, o maršrutizatorius stabdo CSI."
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
  - lhcp
  - rhcp
  - antennas
keywords: ["ESP32-C5 CSI", "WiFi CSI buvimo aptikimas", "WiFi kvėpavimo aptikimas", "LHCP RHCP antenų izoliacija", "ESP32 kanalo būsenos informacija"]
---

Pagaliau turėjau laisvo laiko ir išbandžiau WiFi jutimą pats, su keliais pakeitimais. Išsiskiria dvi problemos: tiesioginis signalas tarp antenų per stiprus, o kanalo būsenos informacija (CSI), kuria plokštės jaučia aplinką, užstringa, kai plokštė prisijungia prie namų maršrutizatoriaus. Pirmoji neišspręsta. Antrajai yra priežastis, prisijungimas prie maršrutizatoriaus, o jutimo versija jos išvengia, nes pati kuria prieigos tašką.

Kodas yra prototipas: [xpol-csi](https://github.com/itohio/xpol-csi/tree/86cbc1ddaa37cdd97ed3e778867ec442a47e1e52) GitHub, ESP-IDF C++ su PlatformIO, dviem Seeed Studio XIAO ESP32-C5 plokštėms su viena kairinės (LHCP) ir viena dešininės (RHCP) apskritiminės poliarizacijos antena.

## Įranga

Dvi plokštės sulituotos šalia viena kitos. Jos bendrauja UART ir turi bendrą maitinimą.

- Plokštės pačios nusprendžia, kuri yra **lyderis**, o kuri **sekėja**.
- Lyderis per savo WiFi prieigos tašką talpina web programėlę.
- Abi plokštės apšviečia kambarį ESP-NOW transliuojamais kadrais 100 Hz dažniu, viename kanale, kurį paleidimo metu parenka lyderis, ir kiekviena jaučia kitos kadrus.
- Sekėja siunčia savo požymius lyderiui per UART. Judesį, žmogaus buvimą ir kvėpavimą randantis filtravimas veikia pačiose plokštėse, o jį aprašo README [DSP skyrius](https://github.com/itohio/xpol-csi/blob/86cbc1ddaa37cdd97ed3e778867ec442a47e1e52/README.md#dsp).

Norėjau turėti galimybę keisti WiFi kanalus, bet tada prieigos taškas neveikė.

Programinė įranga yra ESP-IDF. TinyGo atnaujinti atsisakiau, nes tai pareikalautų per daug pastangų vienos nakties eksperimentui.

> Preview note, removed before publishing: photo slot 1 of 6. The proof of concept: both C5 boards soldered side by side, with the UART and power wires visible.

## LHCP iš vienos pusės, RHCP iš kitos

Judesys daugiausia yra atspindys. Idėja: vienoje plokštėje LHCP, kitoje RHCP antena, kad poliarizacija iš dalies filtruotų atspindžius.

Darbinė prielaida: atspindys pakeičia sukimosi kryptį, todėl priešingos krypties antena turėtų labiau teikti pirmenybę atspindėtai energijai nei tiesioginiam keliui.

> Preview note, removed before publishing: photo slot 2 of 6. The two antennas, one LHCP and one RHCP, in place on the boards.

## Tiesioginio kelio problema

Tiesioginis signalas tarp antenų yra per stiprus. Kas negerai su geometrija:

- Antenos arti viena kitos, todėl atskyrimas yra artimajame lauke.
- Tarp jų esantis ekranas mažesnis už minimalų reikiamą dydį ir stovi netinkamu atstumu.
- Šalia antenų yra metalinė lentyna.
- Antenos prastai sulygiuotos.

Ekranui panaudojau dūmų nusiurbėjo filtro putas, kurios gulėjo be darbo. Jų varža apie 600 kΩ per 5 mm, tad nusprendžiau, kad tai geriau nei nieko kaip savadarbis RF sugėriklis. Tiesioginio signalo tai neįveikė. Ar putos apskritai ką nors sugeria WiFi dažniais, nežinoma. Tai išsiaiškinti reikėtų dviejų kryptinių arba rago antenų, kurių neturiu, nors galbūt pasigaminsiu, ir bekyšulinės kameros, kurios irgi neturiu. Taigi putos yra spėjimas.

> Preview note, removed before publishing: photo slot 3 of 6. The separator with the foam absorber between the two antennas.

Perkeliodamas antenas pasiekiau **26 dB** atskyrimą. Paskui klijai sukietėjo, ir atskyrimas grįžo į maždaug **4–8 dB**. Atskyrimo skaičiai yra RSSI.

## Kaip atrodo jutimas

Lyderio web programėlė realiu laiku rodo kvėpavimo kreivę, spektrogramas ir CSI subnešlius.

> Preview note, removed before publishing: photo slot 4 of 6. A screenshot of the web app showing the breathing trace.

> Preview note, removed before publishing: photo slot 5 of 6. A screenshot of a spectrogram.

> Preview note, removed before publishing: photo slot 6 of 6. A screenshot of the CSI traces, the subcarrier plot.

Kvėpavimo grafiką gavau, kai atskyrimas buvo didelis. Tačiau spektrogramose matosi triukšmas, tad kvėpavimo kreivė gali būti tiesiog triukšmas.

## Maršrutizatoriaus strigimas

Vienu metu talpinti prieigos tašką ir srautu siųsti dvejetainius kadrus į web programėlę, kartu su realaus laiko jutimo duomenimis ir kanalo subnešliais, veikia. Čia problemų nėra.

CSI sugadina prisijungimas prie maršrutizatoriaus. Plokštei, kurios WiFi stotis (kliento pusė) prisijungusi prie namų maršrutizatoriaus, CSI buferis užstringa per 40–120 sekundžių nuo įjungimo, su savo prieigos tašku ar be jo. Sekėja niekada neprisijungia prie tinklo ir niekada neužstrigo.

Strigimo detalės:

- CSI toliau praneša galiojančius kadrus, bet visos reikšmės vienodos. Paketai baitas į baitą vienodi.
- Tai išlieka po programinio perkrovimo ir perkrovimo.
- Dingsta tik atjungus maitinimą. Reikia ištraukti abu USB laidus, nes plokščių 5 V linijos sujungtos.

Todėl programinė įranga kiekvienai versijai turi vieną tinklo režimą. Versija `step4_*` kuria prieigos tašką ir skirta jutimui. Versija `debug_*` jungiasi prie maršrutizatoriaus ir duoda užstrigusį lyderio imtuvą, todėl jutimui netinka.

## Kur dabar esame

Plokštės filtruoja buvimą, judesį ir kvėpavimą. Šalia jų judantis žmogus aptinkamas, o jokioje miego sesijoje kvėpavimo linijos nematyti. Ar kvėpavimas tikras, neaišku, nes spektrogramose matosi triukšmas. Tiesioginis kelias tarp antenų per stiprus, o klijai parodė, kokie trapūs buvo tie 26 dB. Maršrutizatoriaus strigimas turi priežastį, o jutimo versija veikia be jos. Repo [STATE.md](https://github.com/itohio/xpol-csi/blob/86cbc1ddaa37cdd97ed3e778867ec442a47e1e52/STATE.md) aprašo dabartinę eksperimento būseną.

Tai pirmieji žingsniai link kažko įdomesnio. Dalis tolesnių CSI eksperimentų labai susiję su FPV.

> Preview note, removed before publishing: the Lithuanian text needs a native read before it goes live.
