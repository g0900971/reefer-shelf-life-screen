# Data sheet for rebuilding the maritime instance (reefer cold chain, SE Asia to NE Asia)

Compiled 2026-11-16 from desk research (full citations in Section 0).
Tags used in every table:
- **P151**: value read directly from NGA Pub. 151.
- **P151-J**: Pub. 151 junction-point sum (Pub. 151 preface: "it is necessary to find and add distances for the two or more sections").
- **D**: my own derivation from P151 entries. The method is stated for each one. Treat it as an estimate.
- **SEC**: secondary or aggregator web source, unaudited.
- **UNVERIFIED**: I could not find a source. The value is a placeholder or bracket, or the field is blank.

---------------------------------------------------------------------------------------------------
## 0. Key sources (full citations)

| Key | Citation | Where found |
|---|---|---|
| P151 | National Geospatial-Intelligence Agency (2001). *Pub. 151, Distances Between Ports*, 11th ed. Bethesda, MD. | PDF via everyspec: https://everyspec.com/MISC/download.php?spec=NGIA_PUB-151_2001.049282.pdf (msi.nga.mil returned HTTP 503) |
| CPPI23 | World Bank & S&P Global Market Intelligence (2024). *The Container Port Performance Index 2023: A Comparable Assessment of Performance based on Vessel Time in Port.* | https://documents1.worldbank.org/curated/en/099060324114539683/pdf/P17583313892300871be641a5ea7b90e0e6.pdf |
| RMT25 | UNCTAD (2025). *Review of Maritime Transport 2025*, Ch. IV (port performance; data from Clarksons Research, March 2025). | https://unctad.org/system/files/official-document/rmt2025ch4_en.pdf |
| TYO22 | Tokyo Metropolitan Government, Bureau of Port and Harbor (2022). *Oceangoing Container Liners to/from Port of Tokyo, as of July 1, 2022.* | https://www.kouwan.metro.tokyo.lg.jp/business/gaikou_english.pdf |
| ONE-JP26 | Ocean Network Express (2026). *2026 East Asia - Japan Service*, effective April 2026, "as of March 23, 2026". | https://au.one-line.com/sites/australia/files/2026-04/2026%20East%20Asia%20-%20Japan%20Service.pdf |
| ONE-HK26 | Ocean Network Express (East Asia) Ltd. (2026). *2026 JUN Vessel Schedule Export (WK22-WK26)*, Asia. | https://hk.one-line.com/sites/hongkong/files/schedules/2026-06/Asia_4.pdf |
| ONE-JTV3-18 | Ocean Network Express (2018). *JTV3: Japan Thailand Vietnam 3*, service sheet, last update 18-Mar-2018. | https://au.one-line.com/sites/g/files/lnzjqr1486/files/04-03_EastAsia_Japan_Thailand_Vietnam_3_2.pdf |
| SI-Dec25 | Sea-Intelligence (26 Jan 2026). "Global schedule reliability drops to 62.8% in December 2025" (GLP issue 173), press release. | https://www.sea-intelligence.com/press-room/368-global-schedule-reliability-drops-to-62-8-in-december-2025 |
| SI-Jul26 | Sea-Intelligence July-2026 port-level reliability, as reported by Container News, "Sea-Intelligence: sharp reliability drop from Asian port congestion" (2026), and others. Container News returned HTTP 403, so the figures come from search-engine extracts. | https://container-news.com/sea-intelligence-sharp-reliability-drop-from-asian-port-congestion/ ; https://www.freightwaves.com/news/new-data-shows-on-time-container-shipping-suffers-biggest-drop-in-5-years |
| KN-Jul24 | Kuehne+Nagel news digest of Lloyd's List (11 Jul 2024). "Vessel waiting time reduced at Singapore's jammed port, says PSA." | https://mykn.kuehne-nagel.com/news/article/vessel-waiting-time-reduced-at-singapores-jam-11-Jul-2024 |
| gCap-May24 | gCaptain / The Loadstar (31 May 2024). "Singapore reopens defunct container terminals to tackle vessel bunching." | https://gcaptain.com/singapore-reopens-defunct-container-terminals-to-tackle-vessel-bunching/ |
| OI-2020 | Ocean Insights rollover data, reported by Seatrade Maritime News (Oct 2020), "Up to a third of cargo rolled over at transhipment hubs: Ocean Insights." The page returned HTTP 403, so the figures come from search extracts. Dec-2020 figures are from Seatrade (Jan 2021), "Container cargo rollovers at major ports increase 75% in December." | https://www.seatrade-maritime.com/containers/up-to-a-third-of-cargo-rolled-over-at-transhipment-hubs-ocean-insights ; https://www.seatrade-maritime.com/containers/container-cargo-rollovers-at-major-ports-increase-75-in-december |
| P44-2021 | project44 data reported by Hellenic Shipping News / The Edge (12 Nov 2021). "Port Klang has highest container rollover percentage of 58.45% in 2021." | https://www.hellenicshippingnews.com/?p=896426 |
| LL-PK21 | Lloyd's List (2021). "Port Klang dismisses 'inaccurate' high rollover rate claim" (PKA: 12% in Apr 2021 vs project44 64%). Paywalled; content from search extract. | https://lloydslist.com/LL1136787/Port-Klang-dismisses-inaccurate-high-rollover-rate-claim |
| SJ-Mar25 | Taylor, G. (4 Mar 2025). "Container dwell escalates in Singapore, Northern Europe amid port congestion." *Sourcing Journal* (via Yahoo). Cites EconDB. | https://www.yahoo.com/news/container-dwell-escalates-singapore-northern-180000132.html |
| COGO | Cogoport port-info pages, "Port Statistics: monthly dwell times" (Sep 2025 to Feb 2026). **No data source or method stated (SEC).** | https://www.cogoport.com/knowledge-center/resources/port-info/{SGSIN,MYPKG,HKHKG,TWKHH,KRPUS,THLCH,VNSGN,VNHPH,IDJKT,IDSUB,CNSHA,JPTYO} |
| LNSW24 | Indonesia National Single Window Agency (LNSW) dwelling-time statistics for 2024, as reported by DDTCNews (2025). | https://news.ddtc.co.id/berita/nasional/1808265/dwelling-time-tercatat-rata-rata-288-hari-pada-2024 |
| GSV17 | Goedhals-Gerber, L.L., Stander, C., van Dyk, F.E. (2017). "Maintaining cold chain integrity: Temperature breaks within fruit reefer containers in the Cape Town Container Terminal." *Southern African Business Review* 21: 362-384. | https://unisapressjournals.co.za/index.php/SABR/article/download/11148/5543/56814 |
| HL-SG24 | Hapag-Lloyd (2024). *Hapag-Lloyd Shipping Guarantee Terms* (06.09.2024). | https://www.hapag-lloyd.com/content/dam/website/downloads/pdf/Hapag-Lloyd_Shipping_Guarantee_Terms06092024.pdf |
| DRW-IACI | Drewry Intra-Asia Container Index, weekly update of 5 Oct 2026, reported by Hellenic Shipping News. | https://www.hellenicshippingnews.com/?p=1150538 |

---------------------------------------------------------------------------------------------------
## 1. Sea distances (nautical miles, actual shipping routes)

Port positions in Pub. 151:
- Ho Chi Minh is the Saigon port (10 deg 46'N 106 deg 42'E). Cat Lai is a few nm downstream. Cai Mep is about 35 nm nearer the sea.
- Bangkok is the river port (13 deg 43'N). Pub. 151 has **no Laem Chabang entry**.
- Port Kelang is listed as "Port Swettenham". Its junction is Singapore = 210.
- Tokyo is defined as "add 10 miles to Yokohama distances".
- Kaohsiung is "Kao-hsiung Kang". It has almost no entries. Tso-ying (22 deg 42'N, about 5 nm N of Kaohsiung harbour) has a few.

**Laem Chabang derivation (D-LCB).**
- LCB-to-X (X a southbound destination) = Bangkok-to-X minus about 35 nm. This removes the Chao Phraya channel. LCB lies about 30-40 nm nearer the Gulf on a southbound route.
- LCB-to-X (X a northbound destination) = HCM-to-X + 499. The 499 = Bangkok-Busan (2,533) minus HCM-Busan (1,999) minus 35.
- The southbound value is cross-checked by a SEC figure: LCB-Singapore 805 nm.

### 1a. Origin to hub
| From \ to | Singapore | Port Klang | Hong Kong | Kaohsiung | Busan (as hub) |
|---|---|---|---|---|---|
| Cat Lai (HCMC) | **649** P151 | **859** P151-J (649+210) | **917** P151 | **1,131** P151 (to Tso-ying) | **1,999** P151 |
| Hai Phong | ~1,361 D (HPH-HCM 802 + HCM-SIN 649 - 2x45 Saigon river leg) | ~1,571 D (+210) | **477** P151 (via Hainan Strait) | <= ~820 D (HPH-HK 477 + HK-Tso-ying 343, upper bound) | <= ~1,621 D (via HK: 477+1,144) |
| Laem Chabang | ~807 D-LCB (Bangkok 842 - 35); SEC 805 | ~1,017 D (807+210) | ~1,417 D-LCB (917+499) vs ~1,489 D (Bangkok-Vinh Cam Ranh 817 + Cam Ranh-HK 707 - 35): **5% gap, FLAG** | ~1,630 D-LCB (1,131+499) | ~2,498 D-LCB (Bangkok 2,533 - 35) |
| Tanjung Priok (Jakarta) | **525** P151 (526 via Selat Riouw) | **735** P151-J | **1,782** P151 | UNVERIFIED (~1,800-1,850) | **2,836** P151 |
| Tanjung Perak (Surabaya) | **763** P151 | **973** P151-J | **1,925** P151 | UNVERIFIED (~1,900-2,050) | UNVERIFIED |

### 1b. Hub to destination (Tokyo = Yokohama + 10)
| From \ to | Busan | Tokyo | Shanghai |
|---|---|---|---|
| Singapore | **2,502** P151; SEC 2,528 (1%) | **2,899** P151 (2,889 to Yokohama, via Balintang Channel) | **2,207** P151 |
| Port Klang | **2,712** P151-J | **3,109** P151-J | **2,417** P151-J |
| Hong Kong | **1,144** P151 | **1,595** P151 (1,585 to Yokohama) | **824** P151 (HK table) / **831** P151 (Shanghai table): two routings |
| Kaohsiung | ~940 SEC (freight-site figure; great-circle is 880) UNVERIFIED | UNVERIFIED (~1,250-1,300) | UNVERIFIED (Keelung-Shanghai 447 P151; Kaohsiung adds roughly 200) |
| Busan (as hub) | - | **675** P151 (665 to Yokohama) | **491** P151 |

### 1c. Hub to hub
| Pair | nm | Source |
|---|---|---|
| Singapore-Port Klang | **210** | P151 |
| Singapore-Hong Kong | **1,454** | P151 |
| Singapore-Busan | **2,502** | P151 |
| Hong Kong-Kaohsiung (Tso-ying) | **343** | P151 |
| Hong Kong-Busan | **1,144** | P151 |
| Singapore-Kaohsiung | UNVERIFIED (~1,620-1,650) | none found |
| Kaohsiung-Busan | ~940 | SEC (aggregator) |
| Busan-Shanghai | **491** | P151 (north of Cheju Do) |
| Shanghai-Yokohama | **1,040** via Osumi Kaikyo / **1,117** via Naikai | P151 |

### 1d. Plausible direct origin to destination
| Pair | nm | Source |
|---|---|---|
| HCMC-Busan | **1,999** | P151 |
| HCMC-Shanghai | **1,679** | P151 (via Bonham Strait) |
| HCMC-Tokyo | **2,429** | P151 (2,419 + 10) |
| Hai Phong-Shanghai | **1,285** | P151 (via Hainan Strait, Steep Is. Pass) |
| Hai Phong-Busan | ~1,621 upper bound via HK | D |
| Hai Phong-Tokyo | ~2,072 upper bound via HK (477+1,595); Hai Phong-Kobe is 1,833 P151 | D |
| Laem Chabang-Busan | ~2,498 | D-LCB |
| Laem Chabang-Shanghai | ~2,178 | D-LCB |
| Laem Chabang-Tokyo | ~2,928 | D-LCB |
| Jakarta-Busan | **2,836** | P151 |
| Jakarta-Shanghai | **2,522** | P151 |
| Jakarta-Tokyo | **3,204** | P151 (3,194 + 10; east of Direction Is., Selat Gaspar) |
| Surabaya-Shanghai | **2,626** | P151 (Shanghai table) |
| Surabaya-Tokyo | **3,102** | P151 (3,092 + 10) |
| Surabaya-Busan | UNVERIFIED | none found |

### 1e. Disagreement flags (> 5%)
1. **Bangkok/LCB-Singapore.**
   - P151 gives 842 (Bangkok).
   - A Breezada snippet gives 731 for "Bangkok Port aka Laem Chabang", i.e. -13%. The page returned 403.
   - An unattributed snippet gives Singapore-Bangkok (Klong Toey) 917, i.e. +9%.
   - My D-LCB value of 807 agrees with a SEC 805.
2. **LCB-HK.** My two derivations differ by 5.1% (1,417 vs 1,489).
3. **Kaohsiung-Busan.** SEC 940 vs great-circle 880. No authoritative routed value was found.

Distances computed as great-circle x 1.2 (a common shortcut) disagree with the sourced values by more than 5% on 19 of 24 comparable arcs:

| Arc | Great-circle x 1.2 | Sourced | Gap |
|---|---|---|---|
| LCB-Port Klang | 727 | ~1,017 | **-28%** (crosses the Malay Peninsula) |
| HCMC-Port Klang | 675 | 859 | **-21%** |
| HPH-Port Klang | 1,340 | ~1,571 | **-15%** |
| Singapore-Busan | 2,964 | 2,502 | **+18%** |
| Singapore-Tokyo | 3,435 | 2,899 | **+18%** |
| Surabaya-Singapore | 884 | 763 | **+16%** |
| Jakarta-Tokyo | 3,728 | 3,204 | **+16%** |
| HCMC-Tokyo | 2,793 | 2,429 | **+15%** |
| LCB-Shanghai | 1,890 | ~2,178 | **-13%** |
| Singapore-Shanghai | 2,469 | 2,207 | **+12%** |

On sourced distances Singapore, not Port Klang, is the nearer southern hub for every origin.

Cross-checks I could not run:
- **No second independent source for most pairs.** sea-distances.org gave a TLS error. ports.com refused the connection. The `searoute` Python package (Eurostat MARNET network) was later used as the second source (data_v2/distances.csv).
- **Recommendation:** run `searoute` (or the NGA online DBP tool once msi.nga.mil is back) on all pairs as the second source. Flag any pair that differs by more than 5%.

---------------------------------------------------------------------------------------------------
## 2. Liner services (reefer-relevant, intra-Asia, northbound)

### 2a. Published services found
| Carrier / service | Rotation (as published) | Freq. | Transit (published or derived from pro-forma) | Source |
|---|---|---|---|---|
| ONE **JTi** (Japan-Thailand-Vietnam-ISC) | Tokyo-Yokohama-Shimizu-Nagoya-Osaka-Kobe-Cai Mep-Laem Chabang-Singapore-Port Klang-Nhava Sheva-Pipavav-Karachi-Bin Qasim-Colombo-Laem Chabang-Cai Mep-Tokyo | weekly | LCB (ETD Tue) to Cai Mep (ETA Fri / ETD Sat) to Tokyo (ETA Sat): **LCB-TYO ~11 d, CMP-TYO ~7 d**. Derived from pro-forma days, because the transit table did not extract cleanly. | ONE-JP26 |
| ONE **JID** (Japan-Indonesia) | Kobe-Tokyo-Yokohama-Shimizu-Yokkaichi-Nagoya-Singapore-Jakarta-Singapore-Cai Mep-Kobe | weekly | **JKT-TYO 19 d, JKT-UKB 17 d; CMP-TYO ~10 d** (transit table) | ONE-JP26 |
| ONE **JSM** (Japan-Straits-Malaysia) | Tokyo-Yokohama-Nagoya-Kobe-Keelung-Hong Kong-Port Klang-Singapore-Tokyo | weekly | **SIN (ETD Fri) to TYO (ETA Sat) ~8 d** (pro-forma) | ONE-JP26 |
| ONE **JSM3** | Osaka-Kobe-Nagoya-Yokohama-Tokyo-Hong Kong-Singapore-Port Klang-Cai Mep-Shekou-Osaka | weekly | not extracted | ONE-JP26 |
| ONE **JVH** (Japan-Vietnam-Haiphong) | Hakata-Tokyo-Shimizu-Nagoya-Kobe-Pusan-Keelung-Kaohsiung-Haiphong-Kaohsiung-Hakata | weekly | **HPH (ETD Wed) to TYO (ETA Wed) ~7 d** (pro-forma), via Kaohsiung | ONE-JP26 |
| ONE **JTV3** (2018, historical) | Tokyo-Yokohama-Nagoya-Kobe-Hong Kong-Cat Lai-Laem Chabang-Hong Kong-Tokyo | weekly | **LCH-HKG 4 d, LCH-TYO 9 d; SGN(Cat Lai)-TYO 11 d** | ONE-JTV3-18 |
| ONE **KCS** (Korea-China-Straits) | Pusan-Shanghai-Xiamen-Singapore-Port Kelang-Laem Chabang-**Haiphong**-Shekou-Pusan. Haiphong was added with first Pusan call on 18 Oct 2025. | weekly, 28-day round | Shekou-Pusan 6 d (ONE-HK26) | Port Technology International (2025), https://www.porttechnology.org/news/global-trade/one-expands-kcs-service-with-new-haiphong-port-call/ (via search extract; 403 on fetch); ONE-HK26 |
| ONE AX1 / AX2 / KC2 / KCI (ex HK/South China) | Yantian or Shekou-Hong Kong-Pusan (then Busan T/S to Japan secondary ports) | weekly each; **blank sailings in 1-2 of 5 weeks** in Jun 2026 | **HK-Pusan 4-7 d** (AX2 4 d, AX1 7 d, KC2/KCI 5 d). CY cut-off is 2-3 d before ETD. | ONE-HK26 |
| PIL **KCI** (Korea-China-Indonesia) | Busan-Incheon-Shanghai-Ningbo-**Jakarta-Semarang-Ho Chi Minh City-Busan** | weekly, from 13 Oct 2025 | not stated | Baird Maritime (9 Sep 2025), https://www.bairdmaritime.com/shipping/boxships/pacific-international-lines-launches-korea-china-indonesia-service |
| HMM **ICN** string 2 (2023) | Incheon-Qingdao-Busan-**Jakarta-Surabaya-Busan(New Port)**-Busan-Shanghai-Ningbo | not stated (6 x 1,700 TEU) | Busan-Jakarta/Surabaya **~7 d** (southbound) | Hellenic Shipping News / KED Global (26 Sep 2023), https://www.hellenicshippingnews.com/hmm-to-open-fastest-shipping-route-from-s-korea-to-indonesia/ |
| HMM ICN string 1 (2023) | Busan-Shanghai-Ningbo-Ho Chi Minh-Laem Chabang-Incheon-Qingdao-Busan | not stated | not stated | same |
| CNC **KI8** (2025) | Busan-Incheon-Shanghai-Ningbo-Jakarta-Semarang-Ho Chi Minh City-Busan | weekly (first Jakarta call 1 Oct 2025) | not stated | Container News, "CNC celebrates inaugural KI8 service call at Jakarta" (search extract) |
| CNC **JTVS** (2026) | Japan-Thailand-Vietnam. Keelung dropped northbound "to improve transit from Thailand and South Vietnam to Japan". | weekly | not stated | search extract (pulse.bot / CNC notice, 2026), UNVERIFIED |
| Evergreen [Yang Ming] (2022) | Tokyo-...-Kaohsiung-**Surabaya-Jakarta**-Tanjung Pelepas-Pasir Gudang-Kaohsiung-Hong Kong-Shekou-Jakarta-Semarang-**Surabaya-Kaohsiung**-Taipei-Tokyo | weekly, 49-day round | not stated | TYO22 |
| Yang Ming / Wan Hai-Interasia (undated) | Nagoya-Tokyo-Yokohama-Keelung-Kaohsiung-Hong Kong-**Surabaya-Jakarta-Kaohsiung**-Keelung-Xiamen-Nagoya | weekly | not stated | PortNews, https://en.portnews.ru/news/130448 (search extract) |
| Evergreen/Wan Hai/Yang Ming (2025) | Dalian-Tianjin-Qingdao-Ningbo-**Surabaya-Jakarta-Singapore-Port Kelang-Kaohsiung**-Dalian | weekly, 35-day round, from 1 Nov 2025 | not stated | Baird Maritime, https://www.bairdmaritime.com/shipping/boxships/evergreen-wan-hai-and-yang-ming-launch-new-china-southeast-asia-service (search extract) |
| SITC (2022) | Hai Phong-Qinzhou-**Shanghai**-Tokyo-Kawasaki-Yokohama-Shimizu-**Busan**-Shanghai-Xiamen-Hai Phong | weekly, 21-day round | not stated | TYO22 |
| SITC [HASCO, Ningbo Ocean, Sinotrans] (2022) | **Laem Chabang-Ho Chi Minh-Ningbo-Shanghai**-Nagoya-Tokyo-Yokohama-Shanghai-Ningbo-Xiamen-Ho Chi Minh-Bangkok-Laem Chabang | weekly, 63-day round | not stated | TYO22 |
| Interasia/Wan Hai (2022) | Tokyo-Yokohama-Shanghai-Hong Kong-**Cat Lai**-Danang-Hong Kong-Shekou-Xiamen-Tokyo | weekly, 21-day round | not stated | TYO22 |
| COSCO / HASCO (2022) | Tokyo-Yokohama-Nagoya-Moji-Yantian-Nansha-Hong Kong-**Hai Phong**-Qinzhou-Hong Kong-Xiamen-Tokyo; HASCO Hai Phong-Nansha-Hong Kong-Taichung-Shanghai-Tokyo-Yokohama | weekly | not stated | TYO22 |
| Maersk (2025) | Friday loop calling Busan, Ho Chi Minh, Laem Chabang, Bangkok, Hai Phong | weekly | not stated | Port of Hakata route list, Oct 2025 edition (search extract; PDF now 404), UNVERIFIED |

Aggregator transit (SEC):
- HCMC-Busan: 5 d 7 h (Vung Tau, MSC FE6, Fluent Cargo) to 6 d 16 h (Cogoport).
- Haiphong-Busan: 5 d 5 h to ~6 d.
- Kaohsiung-Busan: 2.5-3.5 d.
- **No carrier-published transit days were found for HCMC-Busan, LCB-Busan, HPH-HK or Surabaya-Kaohsiung.**

### 2b. Direct vs transshipment by O-D pair (judgement from the services above)
| O \ D | Busan | Tokyo | Shanghai |
|---|---|---|---|
| Cat Lai / Cai Mep | **Direct** (PIL KCI, CNC KI8, ONE KVT, MSC FE6 ex Cai Mep) | **Direct** (ONE JTi/JSM3 from Cai Mep; Interasia/Wan Hai from Cat Lai); T/S at HK also realistic | **Direct** (SITC, Interasia via HK) |
| Hai Phong | **Direct** (ONE KCS via Shekou; SITC; Maersk) or **T/S HK** | **Direct** (ONE JVH via Kaohsiung; SITC via Shanghai) | **Direct** (SITC, HASCO) |
| Laem Chabang | **Direct** (HMM ICN-1 via Incheon; KMTC VTS (Flexport listing, undated)); T/S HK | **Direct** (ONE JTi; CNC JTVS; Wan Hai/YM via HK/Kaohsiung) | **Direct** (SITC) |
| Jakarta | **Direct** (PIL KCI, CNC KI8, HMM ICN-2) | **Direct** (ONE JID, 19 d) or **T/S Singapore** (onto JSM, ~8 d) | **T/S Singapore** realistic; southbound-only direct calls on ONE KCI |
| Surabaya | **Direct** (HMM ICN-2) or T/S Singapore | **Same-vessel via Kaohsiung** (Evergreen/YM loops) or **T/S Kaohsiung** | T/S Singapore or Kaohsiung |

**Port Klang:**
- I found no published service that routes Gulf-of-Thailand or Vietnamese reefer cargo to North Asia via Port Klang.
- On P151 distances it is a backtrack of +210 nm beyond Singapore.
- Recommendation: keep Port Klang only as a congested-alternative southern hub, or drop it.

**Cat Lai vs Cai Mep:** the Japan deep-sea loops call Cai Mep, not Cat Lai. A Cat Lai origin is realistic for Interasia/Wan Hai/PIL-type regional loops.

---------------------------------------------------------------------------------------------------
## 3. Container dwell vs vessel time in port

### 3a. Vessel time in port and waiting (ship-level, NOT container dwell)
| Metric | Value | Period | Source |
|---|---|---|---|
| World median time in port, container ships | 0.8 d ("noticeable uptick" by end-2024) | 2024 | RMT25 Fig. IV.6 |
| Average container-ship waiting time (anchorage to berth) | 6.4 h developed / 10.9 h developing (Dec 2024); 5.2 / 10.2 h (Dec 2023) | 2023-24 | RMT25 Fig. IV.7 |
| Average port call duration, global | 40.5 h (36.8 h in 2022); 11.7% (3.71 h) berth idle | 2023 | CPPI23 |
| Average arrival (waiting) hours, SE Asia | 7.4 h (<1,500 TEU and 1,501-5,000 TEU); 5.3-5.5 h (5,001-13,500); 3.7 h (>13,500) | 2023 | CPPI23 Table 2.2 |
| Average arrival hours, NE Asia | 4.7 h (<1,500); 6.2 h (1,501-5,000); 7.3 h (5,001-8,500) | 2023 | CPPI23 Table 2.2 |
| CPPI 2023 rank (lower is better) | Cai Mep 7, Yokohama 9, HK 15, Singapore 17, Kaohsiung 18, Tanjung Priok 23, Port Klang 28, Busan 32, Laem Chabang 45, Tokyo 54, Haiphong 70, Tanjung Perak 101, Cat Lai 111, Shanghai 116 | 2023 | CPPI23 Table E.1 |
| Singapore berth wait, congested | up to **7 d** (late May 2024, Linerlytica); about 3 d later; "2 d or under" (PSA, Jul 2024). **90%** of arriving box ships off-schedule in 2024 vs 77% in 2023. Port stay +22% y/y. | 2024 | KN-Jul24; gCap-May24 (47 ships waiting, 53 working) |
| Port Klang berth wait, congested | about **5 d** | Jul 2024 | KN-Jul24 (Linerlytica) |

### 3b. Schedule reliability (arrival-level)
| Metric | Value | Source |
|---|---|---|
| Global schedule reliability | 65.2-67.4% (Jun-Sep 2025), 61.4% (Oct 2025), 62.8% (Dec 2025) | Sea-Intelligence GLP press releases; SI-Dec25 |
| Average delay of LATE vessel arrivals | 4.68 d (Jul 2025), 4.80 (Aug), 4.88 (Sep), **5.04 d (Dec 2025)** | SI-Dec25 and monthly releases |
| Global reliability, congested month | **56.4%** (Jul 2026; -6.1 pp m/m, sharpest drop since Jan 2021) | SI-Jul26 |
| Port-level on-time arrivals, Jul 2026 | **Singapore 43.2%, Busan 40.9%, Port Klang 33.3%, Shanghai 21.0%, Yantian 48.3%** | SI-Jul26 |
| Intra-Asia lane reliability | **not published.** Sea-Intelligence GLP covers east-west and north-south trades, and seaexplorer states that "Intra Trade services (e.g. Intra-Asia) are out of scope". | K+N seaexplorer report Apr 2026, https://mykn.kuehne-nagel.com/news/article/seaexplorer-schedule-reliability-report-apr26 |

### 3c. Container dwell (yard dwell of boxes, NOT ship time)
COGO monthly averages, Sep 2025 to Feb 2026, in days. The method is undisclosed and the figures are probably all box types. Shown as min-max over the six months.

| Port | Import | Export | Transshipment |
|---|---|---|---|
| Singapore | 1.1-2.1 | 3.4-5.1 | **7.8-8.8** |
| Port Klang | 3.9-6.0 | 3.8-6.6 | **7.6-9.9** |
| Hong Kong | 3.0-5.6 | 5.1-6.4 | **5.7-6.7** |
| Kaohsiung | 6.4-10.1 | 9.1-10.4 | **7.5-8.9** |
| Busan | 3.6-5.4 | 4.9-6.9 | **6.0-6.7** |
| Laem Chabang | 3.5-5.9 | **4.9-5.9** | 3.0-4.5 |
| Ho Chi Minh (VNSGN) | 4.8-6.8 | **3.4-4.5** | 3.9-5.7 |
| Hai Phong | 5.7-8.1 | **5.0-6.4** | erratic (1.7-20.1) |
| Jakarta | 1.5-3.8 | **3.9-4.7** | 5.1-6.5 |
| Surabaya | 2.2-4.0 | **3.4-4.6** | sparse |
| Shanghai | **3.0-7.8** | 4.1-5.0 | 7.7-8.7 |
| Tokyo | **6.1-11.0** (suspect: likely includes empties) | 8.8-13.0 | sparse |

Other container-dwell evidence:
- **Singapore transshipment dwell 7.1 d** (EconDB, early 2025). Source: SJ-Mar25.
- **"Average dwell for transhipment containers used to be five days maximum"** (project44, 2021). Source: P44-2021.
- **Singapore average container dwell 3 d, May-Oct 2022.** Source: World Bank LPI 2023 tracking data, as quoted in press coverage (e.g. Engineering News 21 Apr 2023, https://www.engineeringnews.co.za/article/resilience-reliability-crucial-in-logistics-performance-world-bank-2023-04-21). The lpi.worldbank.org tables returned 403, so the other countries are UNVERIFIED.
- **Indonesia import dwelling time 2024 (official):**
  - National 2.88 d, up from 2.62 d in 2023; target 2.9.
  - **Tanjung Priok 2.73 d.**
  - **Tanjung Perak 3.04 d.**
  - Peak month April 2024: 3.45 d.
  - Source: LNSW24. 2025 national figure: 3.02 d (DDTC headline, https://news.ddtc.co.id/berita/nasional/1816572/2025-dwelling-time-tercatat-rata-rata-302-hari).
- **Reefer export gate-in:** Hapag-Lloyd Thailand states a reefer cut-off of 24 h vs 48 h for dry boxes at Laem Chabang (Hapag-Lloyd, Export Thailand local info, https://www.hapag-lloyd.com/de/services-information/offices-localinfo/east-asia/thailand/local-info/export-thailand.html; search extract). Reefer export dwell is therefore plausibly 1-2 d, well below the all-box export dwell above (inference, UNVERIFIED).

**Modelling implication.** UNCTAD/CPPI measure the ship's stay of hours to about 1.7 d. Container transshipment dwell at the hubs is 6-9 d in the 2025-26 data. The current "delay = vessel port time" design therefore understates hub exposure by roughly an order of magnitude.

---------------------------------------------------------------------------------------------------
## 4. Missed connection (rollover)

| Evidence | Value | Period | Source |
|---|---|---|---|
| Singapore rollover ratio | 19.2-21.5% (Sep 2019, the two reports disagree); 33.3% (Aug 2020); 30.2% (Sep 2020); **42%** (Dec 2020) | 2019-20 | OI-2020 |
| Port Klang rollover ratio | 42.3% (Aug 2020); 28.9% (Sep 2020) | 2020 | OI-2020 |
| Tanjung Pelepas rollover ratio | 29.2% (Aug 2020); 22.7% (Sep 2020) | 2020 | OI-2020 |
| Definition (Ocean Insights) | share of cargo "that left a transshipment port on a different vessel than originally scheduled" | - | OI-2020 |
| project44 annual rollover | Port Klang **58.45%** (2021); Shanghai 38.66%; Rotterdam 51%. Busan, HK, Singapore, TPP "higher than 2020" (no figure). Survey average Apr 2021: **39%** (SCMR). | 2021 | P44-2021; SCMR, https://www.scmr.com/article/rising_rollover_rates_show_worsening_maritime_supply_chain_delays/Supply_Chain |
| Port authority rebuttal | PKA: rollover **12%** in Apr 2021 vs project44 64% | 2021 | LL-PK21 |
| Mainline frequency | Weekly fixed-day loops are the norm (all ONE sheets: "Weekly/Fixed Day Service"). Several independent weekly loops serve SIN-TYO, HK-PUS and KHH-TYO (TYO22 lists at least 6 loops calling both Singapore and Tokyo, and at least 8 calling both Kaohsiung and Tokyo). | 2022-26 | TYO22; ONE-JP26; ONE-HK26 |
| Blank sailings | ONE HK export Jun 2026: KCS blank in 2 of 5 weeks; AX2, JS3 and KCI blank in 1-2 of 4-5 weeks | Jun 2026 | ONE-HK26 |
| Cut-offs | HK: CY/VGM/SI cut-off 2-3 d before ETD. LCB: reefer cut-off 24 h (dry 48 h). | 2026 | ONE-HK26; Hapag-Lloyd TH local info |
| Carrier "roll" tolerance | Hapag-Lloyd pays no roll compensation "if the cargo is transported with an alternative sailing within 2 days after the roll". Maersk Spot's loading guarantee covers the booked vessel or an alternative within a few days (text truncated; reported as 3 d). | 2024-25 | HL-SG24; Maersk FAQ, https://www.maersk.com/support/faqs/loading-guarantee-maersk-spot (search extract; page fetch failed) |
| Minimum connection time (feeder to mainline) at PSA/Busan/HK | **not published** | - | UNVERIFIED |

Suggested discrete mode:
- **Inputs:** with probability p the container misses its planned mainline sailing. It then waits one headway H. With probability b the next sailing is blank or full, adding another H.
- **Penalty for a missed connection:** H = 7 d for a single weekly carrier loop. H can be reduced to 7/k when k loops of the same carrier or alliance serve the hub-destination pair; this is UNVERIFIED as booking flexibility.
- **Mean transshipment dwell:** planned buffer + p(1+b)H.
- **Normal regime check:** 2.5 + 0.15 x 1.2 x 7 = **3.8 d**. This matches the "<= 5 d" pre-congestion statement.
- **Congested regime check:** 3 + berth wait 2 + 0.35 x 1.3 x 7 = **8.2 d**. This matches the Singapore/Port Klang 7-9 d in COGO and SJ-Mar25.

---------------------------------------------------------------------------------------------------
## 5. Reefer handling at terminals

| Item | Evidence | Source |
|---|---|---|
| Off-power per move (export, Cape Town) | Gate-in to plug-in: mean **1 h 52 min**; 76% exceeded the 40-min goal; **15% > 3 h**. Unplug-to-load: **13% < 30 min, 39% < 1 h, 29% 60-89 min** (n = 167). 81% of temperature breaks originated in the terminal. | GSV17 (Southern African Business Review 21, 2017), Jan-Mar 2014 data |
| Industry practice | Reefers "commonly within one hour" connected after arrival or transfer (PPECB procedure 9.2.1a) | Identec Solutions knowledge hub, https://www.identecsolutions.com/reefer-handling-at-terminals-industry-knowledge-hub |
| Insulation tolerance | "within 1-2 deg C of protocol temperature even with average power disconnection periods of 1 to 6 hours" (vendor claim, untested) | Identec Solutions, https://www.identecsolutions.com/news/when-a-reefer-unit-warms-up-understanding-failures-preventing-losses (SEC) |
| Transshipment as a claim cause | Lists "Reefers unplugged and left unpowered during transhipment or restowing at intermediate ports" and "Reefer unplugged too early at discharge port" as recognised causes | Steamship Mutual (2025), *RA118 - Reefer Cargo in Containers*, https://www.steamshipmutual.com/sites/default/files/medialibrary/files/RA118%20-%20Reefer%20Cargo%20in%20Containers.pdf |
| Claim incidence | Reefer = 30% of container claims over 5 years (temperature variation 18%, poor monitoring 7%, mechanical failure 5%). 4.1% (2020) and 11.4% (2021) of container vessels had a reefer claim. | The Swedish Club (19 Oct 2022), "Container focus: refrigerated cargo analysis", https://www.swedishclub.com/news/press-release/container-focus-refrigerated-cargo-analysis/ |
| Plug capacity | Hutchison Laem Chabang C1&C2: **864 reefer plugs** (9,528 ground slots). Terminal A3: **408 plugs**. | https://hutchisonports.co.th/terminal-c1c2/ ; https://hutchisonports.co.th/terminal-a3/ |
| Plug capacity at PSA, Westports, Busan, HK, Kaohsiung | not found | UNVERIFIED |
| Power-interruption incidence per move or per voyage | not found | UNVERIFIED |

---------------------------------------------------------------------------------------------------
## 6. Commercial analogue of "schedule allowance" and prices

| Product | What it buys | Price evidence | Source |
|---|---|---|---|
| Hapag-Lloyd **Shipping Guarantee (SGF / NRA)** | Container "will not be rolled ... at any port of loading or subsequent transshipment port" (ocean leg only, no equipment guarantee) | Compensation **200% of the fee** on a carrier-caused roll; none if re-sailed within 2 d. Cancellation 100%, amendment 50%. Fee by POL/POD and container type. One example found: FE-North Europe USD 500/20' and 1,000/40' (2024 schedule; search extract). **Intra-Asia amount UNVERIFIED.** | HL-SG24; fee PDFs (e.g. https://www.hapag-lloyd.com/content/dam/website/downloads/OLB/ShippingGuaranteeFees_01072025.pdf) blocked |
| **Maersk Spot** | Fixed price with loading guarantee; compensation fee if Maersk fails to load. A cheaper "Rollable" tier pays a per-FFE fee if rolled, applies "across the whole transport plan including transshipment ports", and is "only for non time-sensitive cargo". | Amounts vary by lane and are shown at booking. **UNVERIFIED** | Maersk FAQs, https://www.maersk.com/support/faqs/2025/03/09/maersk-spot-rollable ; https://www.maersk.com/support/faqs/2025/03/09/maersk-spot-compensation-process |
| Later promised delivery date or buffer in the sales contract | Conceptual analogue: letter-of-credit latest-shipment date, delivery window | No published intra-Asia evidence found | UNVERIFIED |
| Intra-Asia spot freight (all box types) | Drewry IACI composite **USD 1,518/FEU** (5 Oct 2026). Shanghai-HCMC 1,377; Shanghai-Singapore 2,073; Busan-Shanghai 146; Yokohama-Shanghai 116. Early Jan 2026 IACI about USD 700/FEU (search extract). | | DRW-IACI |
| HCMC-Busan dry 40' | USD ~500-520 (undated) | | Cogoport rates page (SEC) |
| Reefer surcharge | CNC emergency fuel surcharge (Mar 2026): USD 75/TEU dry, **90/TEU reefer** (aggregator) | | pulse.bot (SEC), UNVERIFIED |
| Reefer freight premium on these lanes | not found | | UNVERIFIED |

---------------------------------------------------------------------------------------------------
## 7. PROPOSED FIVE CORRIDORS

| # | Corridor | Type | Distance (nm) | Service evidence and frequency | Published or derived transit |
|---|---|---|---|---|---|
| C1 | **Cat Lai (HCMC) to Busan** | direct | **1,999** P151 | PIL KCI weekly (from Oct 2025); CNC KI8 weekly; ONE KVT (2024); MSC FE6 ex Vung Tau | 5-7 d (SEC aggregators). 14 kn sailing: 6.0 d. |
| C2 | **Laem Chabang to Tokyo** | direct | **~2,928** D-LCB | ONE JTi weekly (Apr 2026, via Cai Mep); CNC JTVS weekly (2026); Wan Hai/YM loops via HK/Kaohsiung (TYO22) | **~11 d** (ONE JTi pro-forma); 9 d (ONE JTV3, 2018) |
| C3 | **Jakarta to Singapore to Tokyo** (direct alternative: ONE JID) | southern hub | **525 + 2,899 = 3,424** P151 (direct 3,204) | JKT-SIN: many weekly feeders including JID. SIN-TYO: ONE JSM weekly plus at least 5 other Singapore-Tokyo loops (TYO22). | SIN-TYO **~8 d** (JSM pro-forma); same-vessel JKT-TYO **19 d** (JID) |
| C4 | **Hai Phong to Hong Kong to Busan** | **northern hub** | **477 + 1,144 = 1,621** P151 | HPH-HK: COSCO/HASCO/Wan Hai/SITC weekly loops (TYO22). HK-PUS: ONE AX1/AX2/KC2/KCI/KCS weekly (with blank sailings). Direct alternative: ONE KCS via Shekou. | HK-PUS **4-7 d** (ONE-HK26); HPH-HK UNVERIFIED (14 kn: 1.4 d) |
| C5 | **Surabaya to Kaohsiung to Tokyo** | **northern hub** | **~1,950 + ~1,270 ~ 3,220** (both legs UNVERIFIED; direct P151 3,102) | Evergreen/YM weekly loop Surabaya-Kaohsiung-Taipei-Tokyo (TYO22); YM/WH-IA Japan-Indonesia loop; EMC/WHL/YML 2025 loop to Kaohsiung. At least 8 Kaohsiung-Tokyo loops (TYO22). | UNVERIFIED |

- **Fallback for C5** if Kaohsiung distances cannot be verified: **Surabaya to Singapore to Busan**, 763 + 2,502 = **3,265** P151. Direct alternative: HMM ICN-2 Surabaya to Busan New Port. Southbound Busan-Surabaya is about 7 d.
- **Destination coverage:** Shanghai is not a destination in C1-C5. To keep all three destinations, swap C3 to **Jakarta to Singapore to Shanghai** (525 + 2,207 = 2,732 P151; many weekly SIN-SHA loops).

---------------------------------------------------------------------------------------------------
## 8. RECOMMENDED PARAMETERS (normal vs congested)

| Parameter | Normal | Congested | Basis / source |
|---|---|---|---|
| Vessel waiting (anchorage to berth), per call | mean 6-8 h (SEA), 5-6 h (NEA) | Singapore 2-7 d; Port Klang ~5 d | CPPI23 Table 2.2; RMT25; KN-Jul24 |
| Vessel port stay, per call | ~0.8 d median; 40 h mean | +22% (PSA 2024) | RMT25; CPPI23; KN-Jul24 |
| Arrival lateness (P(late), delay given late) | P(late) 0.35-0.39; mean 4.7-5.0 d given late (global) | P(late) 0.57-0.67 at SIN/PUS/PKG; up to 0.79 at Shanghai (Jul 2026) | SI-Dec25; SI-Jul26 (intra-Asia not published) |
| Origin export dwell (reefer, gate-in to load) | 1-2 d (reefer cut-off 24 h) | 3-5 d (all-box export dwell) | Hapag-Lloyd TH local info; COGO (inference for reefer, UNVERIFIED) |
| Hub planned connection buffer | 2-3 d | 3 d | P44-2021 ("<= 5 d" historically); carrier 2-3 d re-sailing tolerance (HL-SG24, Maersk). Not a published MCT. |
| Rollover probability p at hub | **0.15** (range 0.10-0.21) | **0.35** (range 0.29-0.42; disputed 0.58) | OI-2020 (Sep-2019 baseline; 2020 congested); P44-2021; LL-PK21 |
| Penalty per roll H | **7 d** (weekly loop); 3.5 d if two same-alliance loops | 7 d | ONE weekly fixed-day sheets; TYO22 loop counts |
| Second-roll or blank-sailing probability b | 0.2 | 0.3-0.4 | ONE-HK26 (blank in 1-2 of 5 weeks) |
| Implied mean T/S dwell (check) | ~3.8 d | ~8 d | SJ-Mar25 7.1 d; COGO Singapore 7.8-8.8, Port Klang 7.6-9.9, Busan 6.0-6.7, HK 5.7-6.7 |
| Destination import dwell | Busan 3.6-5.4 d; Shanghai ~3 d | Shanghai 6.8-7.8 d | COGO |
| Reefer off-power per handling move | 0.5-1.5 h (target <= 40-60 min) | 2-3 h (15% of boxes > 3 h) | GSV17; Identec/PPECB |
| Moves per transshipment | 2 (discharge to yard plug; unplug to load) | 2 | structural |

---------------------------------------------------------------------------------------------------
## 9. ITEMS I COULD NOT SOURCE
1. **Second independent distance source** for essentially all pairs. sea-distances.org (TLS error), ports.com (refused), searates/searoutes (JS or API), msi.nga.mil (503). The `searoute` package install was blocked.
2. **Pub. 151 gaps:**
   - All Laem Chabang distances (derived from Bangkok).
   - All Kaohsiung legs except HK and HCMC (via Tso-ying).
   - Haiphong-Singapore and Haiphong-Busan (derived).
   - Surabaya-Busan and Jakarta/Surabaya-Kaohsiung.
3. **Carrier-published transit days** for HCMC-Busan, LCB-Busan, Haiphong-HK, Surabaya-Kaohsiung, Kaohsiung-Tokyo. The current KMTC, Sinokor, Heung-A, HMM, Wan Hai and SITC schedule pages are JavaScript-based, so I could not fetch them.
4. **Intra-Asia lane-level schedule reliability and late-arrival delay.** Sea-Intelligence GLP and seaexplorer exclude intra-Asia.
5. **Official transshipment dwell series** (MPA Singapore, BPA, Westports, HK Marine Dept, TIPC). The COGO figures have an undisclosed method. Country-level LPI 2023 dwell tables could not be fetched (403).
6. **Rollover ratios after 2021** at Singapore, Port Klang, Busan, HK and Kaohsiung. Ocean Insights figures are 2019-20 and project44 figures are 2021 and disputed.
7. **Published minimum connection times** (feeder to mainline) at PSA, Busan, HK and Kaohsiung.
8. **Reefer:**
   - Plug counts at PSA, Westports, Busan, HK and Kaohsiung.
   - Unplugged minutes per move at Asian hubs; the only quantitative study found is Cape Town.
   - Incidence of power interruption per move.
   - Terminal monitoring frequency.
9. **Prices:**
   - Intra-Asia Hapag-Lloyd SGF/NRA (fee PDFs blocked).
   - Maersk Spot compensation and Rollable amounts.
   - CMA CGM SpotOn terms.
   - Reefer-specific freight rates and reefer surcharges on these lanes.
10. **UNCTAD country-level median container-ship port time** for 2023-24 (stats.unctad.org portcalls not queried). The 2018-23 series is available from UNCTADstat.
