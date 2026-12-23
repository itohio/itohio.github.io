---
title: "Gyvybės ženklai aptikti: kvėpavimas iš ESP32 WiFi CSI"
date: 2026-10-21
description: "Star Trek tricorderis skaito gyvybės ženklus, o ESP32 kvėpavimą gali skaityti iš WiFi CSI. Kodėl veikia, ESP-IDF kodas, TinyGo ir dviejų antenų idėja."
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
keywords: ["ESP32 CSI", "WiFi CSI kvėpavimo aptikimas", "ESP32-C5 CSI", "WiFi jutimas TinyGo", "gyvybės ženklų aptikimas WiFi"]
---

„Gyvybės ženklai aptikti.“ Ši frazė driekiasi per populiarią ir ne tokią populiarią mokslinę fantastiką, ir mane ji žavi. Žvaigždžių kelio (Star Trek) [tricorderis](https://en.wikipedia.org/wiki/Tricorder) yra žinomiausias pavyzdys: rankinis prietaisas, kuriuo išsamiai ištiriami gyvi daiktai, o medicininė jo versija renka kūno duomenis apie pacientą. Nukreipi jį į kambarį, ir jis žino, kas ten yra ir ar kvėpuoja. Tai fantastika, o aš turiu stalčių ESP32 plokščių. Norėjau pamatyti, kiek arti to stalčius priartėja.

## Gyvybės ženklai radijo bangomis

Fizika sena. Kvėpuojantis žmogus krūtinę pajudina milimetrais, ir tas judesys pakeičia radijo atspindį. MIT [Vital-Radio](https://people.csail.mit.edu/fadel/papers/vitalradio-paper.pdf) 2015 metais tai aprašė taip: kai krūtinė išsiplečia, ji priartėja prie antenos ir signalas grįžta greičiau, o kai susitraukia, signalas užtrunka ilgiau. Sistema sekė kvėpavimą ir širdies ritmą nesiliesdama prie žmogaus, iš 8 metrų atstumo ir iš kito kambario.

Tokių lustų būta jau seniai. Tai buvo specialūs lustai:

- Infineon [BGT60TR13C](https://www.infineon.com/cms/en/product/sensor/radar-sensors/radar-sensors-for-iot/60ghz-radar/bgt60tr13c/) yra 60 GHz radaro jutiklis, kurio nurodytos paskirtys apima širdies, miego ir vyresnio amžiaus žmonių stebėseną.
- Texas Instruments [IWR6843](https://www.ti.com/product/IWR6843) yra 60 GHz mmWave radaro jutiklis judesiui ir kritimams aptikti, o TI analoginio dizaino žurnale yra straipsnis apie bekontaktį gyvybinių rodiklių jutiklį su mmWave.
- Acconeer [impulsiniai koherentiniai radarai](https://www.acconeer.com/products/) jaučia atstumą, buvimą ir mikrojudesį.

Pasikeitė tai, kad dabar hobio plokštė suteikia prieigą prie WiFi radijo taip, kad galiu išmatuoti tuos pačius atspindžius. ESP32 atiduoda kiekvieno gauto paketo kanalo įvertį, o kvėpuojantis kūnas tų paketų kelyje palieka žymę tame įvertyje. 2015 metais tyrėjai parodė, kad [įprasta WiFi įranga gali sekti kvėpavimą ir širdies ritmą miegant](https://www.winlab.rutgers.edu/~yychen/papers/Tracking%20Vital%20Signs%20During%20Sleep%20Leveraging%20Off-the-shelf%20WiFi.pdf). ESP32 tą eksperimentą atkelia ant mano stalo.

Taigi gyvybės ženklai, aptikti hobio plokštės WiFi radiju. Žvaigždžių kelias buvo teisus visą laiką. Dauguma jo technologijų įmanomos. Kol kas jos nepasiekiamos, nes joms trūko tinkamo dėmesio ir išteklių.

## Kaip CSI veikia ESP32

WiFi duomenis siunčia daugeliu siaurų nešlių vienu metu (OFDM subnešliai). Imtuvas turi žinoti, kaip kiekvieną nešlį pakeitė kelias, antraip nieko neiššifruotų, todėl kiekvieno paketo pradžioje jis tai įvertina iš mokymo simbolių. Tas įvertis ir yra kanalo būsenos informacija, CSI. [Espressif dokumentacija](https://docs.espressif.com/projects/esp-idf/en/v5.5.1/esp32c5/api-guides/wifi.html) ESP32-C5 atveju aprašo ją kaip subnešlių kanalo dažnines charakteristikas, įvertintas gavus paketą iš siųstuvo, kiekvieną saugomą dviem ženklinais baitais: pirmiausia menamoji dalis, paskui realioji. Paketo RSSI (gauto signalo stiprumą), triukšmo lygį ir laiko žymą atgalinis iškvietimas (callback) pateikia kartu.

Du skaičiai kiekvienam subnešliui yra daug informacijos. Kūnas kambaryje keičia signalo atšokimą, todėl skaičiai keičiasi. Einantis žmogus juos keičia stipriai. Kvėpavimas keičia juos šiek tiek: [esp-csi](https://github.com/espressif/esp-csi) projektas teigia, kad CSI pakankamai jautrus pajusti subtiliems veiksmams nejudančioje aplinkoje, pavyzdžiui, kvėpavimui ir kramtymui.

Poveikio dydis yra aritmetika. Krūtinė pasislenka keliais milimetrais, o atspindys keliauja ten ir atgal, todėl kelias pasikeičia maždaug dvigubai daugiau. Prie 5 GHz bangos ilgis yra 60 mm, taigi 5 mm krūtinės judesys pakeičia kelią 10 mm, tai maždaug šeštadalis bangos ilgio, arba 60 laipsnių fazės. Prie 2,4 GHz bangos ilgis yra 125 mm, ir tas pats judesys duoda apie 29 laipsnius. Todėl 5 GHz padeda, o C5 turi 5 GHz WiFi 6.

Naudoju amplitudę, o ne fazę. Dvi plokštės turi atskirus kvarcus, todėl fazė tarp jų dreifuoja ir yra netinkama, o kiekvieno subnešlio amplitudė seka kūną. Be to, kiekvieną subnešlį veikia skirtingai, nes kiekvienas turi kitą bangos ilgį ir kitą daugiakelę sklaidą (signalas atkeliauja keliais atsispindėjusiais keliais): vieni stipriai juda nuo kvėpavimo, kiti vos vos. Aukščiau minėtame straipsnyje parenkami subnešliai, kurių amplitudė kinta labiausiai, o eilutė filtruojama iki kvėpavimo juostos. Tokia yra ir mano detektoriaus forma.

> Preview note, removed before publishing: photo slot 1 of 6. A screenshot of the CSI traces, the subcarrier plot, from the leader's web app.

## CSI su C++ ant ESP-IDF

Mano kodas yra [xpol-csi](https://github.com/itohio/xpol-csi/tree/86cbc1ddaa37cdd97ed3e778867ec442a47e1e52): ESP-IDF C++ su PlatformIO, dviem Seeed Studio XIAO ESP32-C5 plokštėms.

Abi plokštės apšviečia kambarį ESP-NOW (Espressif ryšio protokolu be prisijungimo) transliuojamais kadrais 100 Hz dažniu, viename kanale, kurį paleidimo metu parenka lyderis, ir kiekviena jaučia kitos kadrus. CSI kelią sudaro keturi iškvietimai: [įjungti promiscuous režimą, nustatyti CSI konfigūraciją, užregistruoti atgalinį iškvietimą ir įjungti CSI](https://github.com/itohio/xpol-csi/blob/86cbc1ddaa37cdd97ed3e778867ec442a47e1e52/src/radio.cpp#L408-L413). Promiscuous režimas reiškia, kad radijas perduoda aukštyn kiekvieną išgirstą kadrą, ne tik tuos, kurie skirti plokštei. [Atgalinis iškvietimas](https://github.com/itohio/xpol-csi/blob/86cbc1ddaa37cdd97ed3e778867ec442a47e1e52/src/radio.cpp#L169-L211) veikia WiFi užduotyje, todėl jis tik išmeta blogus kadrus ir nukopijuoja subnešlius į žiedinį buferį. Vartotojo užduotis skaito žiedą, palieka 16 parinktų subnešlių amplitudę ir paleidžia filtrus. Juos aprašo README [DSP skyrius](https://github.com/itohio/xpol-csi/blob/86cbc1ddaa37cdd97ed3e778867ec442a47e1e52/README.md#dsp): judesio detektorius ir kvėpavimo detektorius, ieškantis linijos kvėpavimo juostoje.

Plokštės pačios nusprendžia, kuri yra lyderis, o kuri sekėja. Lyderis per savo prieigos tašką talpina web programėlę ir realiu laiku rodo duomenis: kvėpavimo kreivę, spektrogramas ir CSI subnešlius.

> Preview note, removed before publishing: photo slot 2 of 6. A screenshot of the web app showing the breathing trace.

> Preview note, removed before publishing: photo slot 3 of 6. A screenshot of a spectrogram.

Vienam dalykui šiame kode reikia dėmesio. Plokštei, kurios WiFi stotis (kliento pusė) prisijungusi prie namų maršrutizatoriaus, CSI buferis užstringa per 40–120 sekundžių nuo įjungimo: galiojantys kadrai, bet baitas į baitą vienodos reikšmės, ir išvalo tik maitinimo atjungimas. Todėl programinė įranga kiekvienam variantui turi vieną tinklo režimą: `step4_*` kuria savo prieigos tašką ir skirtas jutimui, o `debug_*` jungiasi prie maršrutizatoriaus ir jutimui netinka.

## Nuo C++ prie TinyGo

TinyGo yra Go mažoms erdvėms, ir būtent ten noriu šio kodo. TinyGo WiFi paketas ESP lustams yra [espradio](https://github.com/tinygo-org/espradio). CSI API jis neturi, bet CSI kodas jau yra: Espressif iš anksto sukompiliuotose WiFi bibliotekose (blob'uose), kurias espradio sujungia ESP32, C3, S3, C5 ir C6, yra `esp_wifi_set_csi` ir jo giminaičiai. Espradio inicializacija nustato [`csi_enable = 0`](https://github.com/tinygo-org/espradio/blob/d9a7d2abc8b0c3caf0ec5b455ef05917c052fcfc/radio.c#L238), ir espradio niekur neregistruoja CSI atgalinio iškvietimo.

Trūksta klijų, ir jų nedaug: inicializuojant įjungti CSI, perduoti konfigūraciją ir kiekvieno atgalinio iškvietimo subnešlius nukopijuoti į žiedinį buferį, kurį gali skaityti Go. Rust [esp-radio](https://github.com/esp-rs/esp-hal/blob/main/esp-radio/src/wifi/csi.rs) tą patį padarė su tais pačiais blob'ais. C5 yra kita pusė: TinyGo kūrimo šakoje yra [XIAO ESP32-C5 taikinys](https://github.com/tinygo-org/tinygo/blob/dev/targets/xiao-esp32c5.json), o espradio jam sukompiliuoja WiFi.

Eksperimentuoju su tais klijais, o tikslas yra juos sujungti į pagrindinį espradio projektą, kad „CSI TinyGo“ būtų paketas, kurį gali importuoti bet kas. C++ programinė įranga lieka etalonu, kurį Go versija turi atitikti.

> Preview note, removed before publishing: place the first CSI-in-TinyGo result here, if it lands before this post goes live. Until then the section stays as written.

## Dviejų antenų idėja

Judesys daugiausia yra atspindys, o tiesioginis signalas tarp dviejų plokščių yra tai, kas gadina matavimą. Taigi idėja: vienos antenos nulį sutapatinti su kitos antenos nuliu ir naudoti priešingas poliarizacijas: kairinę apskritiminę (LHCP) vienoje plokštėje ir dešininę (RHCP) kitoje. Mano prielaida: atspindys pakeičia sukimosi kryptį, todėl priešingos krypties antena turėtų labiau teikti pirmenybę atspindėtai energijai nei tiesioginiam keliui. Abi plokštės sulituotos šalia viena kitos ir turi bendrą UART bei maitinimą.

Šiek tiek nepavyko. Net kai nuliai sutapatinti, o poliarizacijos priešingos, tiesioginis atspindys nuo aplinkos vis tiek užgožia antros plokštės analoginį skaitmeninį keitiklį (ADC).

Gana gerą signalo ir triukšmo santykį gavau antenas perkeldamas ranka. Perkeliant į tiesioginį kelią patenka sugėriklis arba antenos kiek išsiderina. Jų derinimas yra atviras klausimas, ir mano tinySA spektro analizatorius gali jį parodyti. Norėjau įrodyti koncepciją per vieną ar du vakarus, ir ji šiek tiek suveikė.

> Preview note, removed before publishing: photo slot 4 of 6. The proof of concept: both C5 boards soldered side by side, with the UART and power wires visible.

> Preview note, removed before publishing: photo slot 5 of 6. The two antennas, one LHCP and one RHCP, in place on the boards.

> Preview note, removed before publishing: photo slot 6 of 6. The separator with the foam absorber between the two antennas.

## Kur dabar esame

Plokštės paleidžia buvimo, judesio ir kvėpavimo filtrus, ir šalia judantis žmogus aptinkamas. Nė vienoje miego sesijoje kvėpavimo linijos nebuvo, o tai, kas spektrogramose atrodo kaip kvėpavimas, gali būti triukšmas. Dviejų antenų idėja yra atvira dalis, o maršrutizatoriaus strigimas turi savo priežastį. Esmė yra CSI ir jo perkėlimas į TinyGo, o viskas prasidėjo nuo susižavėjimo Star Trek ir jo gyvybės ženklais.

Kai kurie tolesni CSI eksperimentai labai susiję su FPV.

> Preview note, removed before publishing: the Lithuanian text needs a native read before it goes live.
