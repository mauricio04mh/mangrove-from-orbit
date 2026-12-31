# Stage 5: evolution of the mangrove

Goal (lineas-de-trabajo.pdf, stage 5): measure where the mangrove gained, lost or recovered between 2017-18 (right
after hurricane Irma, September 2017), 2019-20 and 2024-25, by zone, and compare the trend with GMW v4.1. Zapata,
almost stable in GMW (−0.2 % between 2018 and 2025), is the control: a sound change map must find it almost stable.

Steps:

1. **Temporal transfer** (`scripts/evolution_transfer.py`): are the maps of every season as good as the one of the
   season the models learnt from? And what change does GMW itself see? (this page, below)
2. **Raw change** (`scripts/evolution_change.py`): cross the maps pixel by pixel into stable, gain and loss, with the
   model's threshold and with a threshold per season that takes out the drift found in step 1 (this page, below).
3. **Filter false changes** (`scripts/evolution_filters.py`, `src/mangrove/change.py`): clear probability on both
   sides of a change, and an HMM decoded with Viterbi (this page, below).
4. **Maps and tables** (`scripts/evolution_maps.py`): the maps of the three moments, the change map, the change
   table by zone, the figures, and a check of the timing found in step 3 (this page, below).

## Run

After mapping every season with both models (`scripts/unet_predict.py --season ...`,
`scripts/rf_predict.py --season ...`):

    python scripts/evolution_transfer.py
    python scripts/evolution_change.py
    python scripts/evolution_filters.py
    python scripts/evolution_maps.py

The first two take a few seconds, the third a few minutes. They write `reports/tables/evolution_transfer.csv`,
`evolution_gmw_change.csv`, `evolution_thresholds.csv`, `evolution_change.csv`, `evolution_filters.csv` and
`evolution_choice.csv`, and the last one `evolution_by_zone.csv`, `evolution_irma.csv`, the change files
`data/processed/change/unet/<block>.tif` and three figures in `reports/figures/` (columns, bands and figures
described in each script's docstring).

## Step 1: temporal transfer

Each season's map is compared pixel by pixel with GMW v4.1 of its year (2017-18 with GMW 2018, 2019-20 with 2020,
2024-25 with 2025), over the same comparable pixels for every season and model (counted once, with inputs in every
season and at least 2 clear dates in every composite; 96.8 % of the counted pixels). GMW is made the same way every
year, so a change in agreement with it from one season to another is the model's doing, not the mangrove's.

### What GMW sees (the trend to compare with)

| Region | GMW 2018 (ha) | GMW 2025 (ha) | Gain (ha) | Loss (ha) | Net |
|---|---:|---:|---:|---:|---:|
| Ciénaga de Zapata | 35,682 | 35,607 | 1,987 | 2,062 | −0.2 % |
| Norte de Sancti Spíritus y Ciego de Ávila | 27,615 | 28,174 | 2,623 | 2,064 | +2.0 % |
| All | 63,297 | 63,781 | 4,610 | 4,126 | +0.8 % |

The net change is small everywhere but Jardines del Rey (test zone, +12.9 %: 571 ha gained, 228 lost), the zone
nearest to where Irma hit. Even GMW moves ~7 % of its pixels between 2018 and 2025 with almost no net change: part
of that is GMW's own noise, so a pixel-level comparison of our change with GMW's has a floor of disagreement.

### How each season's map agrees with GMW of its year

| Model | Season | IoU vs GMW (95 % interval) | Area vs GMW | Stable mangrove mapped | Stable non-mangrove mapped as mangrove | Best threshold |
|---|---|---|---:|---:|---:|---:|
| U-Net | 2017-18 | 0.620 (0.569–0.665) | +18.6 % | 85.1 % | 19,648 ha | 84 % |
| U-Net | 2019-20 | 0.627 (0.592–0.663) | +29.6 % | 89.7 % | 21,932 ha | 90 % |
| U-Net | 2024-25 | 0.624 (0.579–0.665) | +44.5 % | 94.6 % | 29,028 ha | 94 % |
| RF | 2017-18 | 0.568 (0.520–0.607) | +39.7 % | 87.8 % | 30,316 ha | 55 % |
| RF | 2019-20 | 0.661 (0.609–0.714) | +28.1 % | 91.8 % | 19,325 ha | 65 % |
| RF | 2024-25 | 0.624 (0.575–0.670) | +33.6 % | 90.4 % | 24,725 ha | 71 % |

"Stable" pixels are those GMW gives the same class in 2018, 2020 and 2025. The best threshold is the one that would
score best against GMW of that year (the models use 77 % and 25 %); it is chosen against the very map it is scored
on, so it is a diagnosis, not a result.

### What it means

- **The U-Net transfers in time without losing agreement**: its IoU against GMW is the same in the three seasons
  (0.620, 0.627, 0.624, intervals overlapping). The Random Forest loses ~0.09 in 2017-18. This supports using the
  U-Net for stage 5.
- **But the U-Net's probabilities drift upward season by season**, the same way in almost every zone: the area it
  maps over GMW goes +18.6 % → +29.6 % → +44.5 %, it maps more of GMW's stable mangrove (85 → 90 → 95 %) and also
  more of GMW's stable non-mangrove (19.6 → 21.9 → 29.0 thousand ha), and the threshold that would match GMW best
  climbs 84 → 90 → 94 %. A shift of the whole season, not scattered noise.
- **Consequence for the change map**: crossing the maps as they are would report a large mangrove gain between
  2017-18 and 2024-25 that GMW does not see; most of it would be this drift. The pixel filters of step 3 (high
  probability, HMM) remove scattered noise but not a shift that affects every pixel of a season alike, so the drift
  has to be dealt with first: for example by a threshold per season set where the mangrove is known not to have
  changed, rather than one threshold for all.
- Overestimating GMW even in 2019-20 (+29.6 %) is expected: the U-Net learnt from the label where GMW and WorldCover
  agree, and was scored there; where they disagree it tends to say mangrove. What matters for change is that the
  overestimate is not the same in every season.

GMW is a map, not the ground: agreeing with it is not accuracy. The train and val zones are where the models learnt or
were tuned on 2019-20; there a loss of agreement in another season measures the transfer in time alone.

## Step 2: raw change

The U-Net's maps of two seasons are crossed pixel by pixel: stable, gain (no mangrove, then mangrove) and loss. No
filter of false changes yet; this is the baseline the filters of step 3 must improve on. Three versions of the maps:

- **fixed**: the model's threshold, 77 %, in every season (the maps as `scripts/unet_predict.py` wrote them).
- **calibrated**: one threshold per season, chosen so that the mapped area is the same as in 2019-20 on the
  calibration pixels: the comparable pixels of the train and val zones where GMW gives the same class in 2018, 2020
  and 2025. Where GMW sees no change, the area mapped should not change either.
- **regional**: the same, with a threshold per season and region, each calibrated on the train and val zones of its
  region.

The calibration never looks at the test zones or at the pixels where GMW sees change, so the comparison of our change
with GMW's there stays independent.

### Thresholds

| Version | Region | 2017-18 | 2019-20 | 2024-25 |
|---|---|---:|---:|---:|
| fixed | both | 77 % | 77 % | 77 % |
| calibrated | both | 74 % | 77 % | 86 % |
| regional | Ciénaga de Zapata | 57 % | 77 % | 84 % |
| regional | Norte | 82 % | 77 % | 90 % |

### Net change 2017-18 → 2024-25 by zone

| Zone | Split | Fixed | Calibrated | Regional | GMW 2018 → 2025 |
|---|---|---:|---:|---:|---:|
| Zapata: ensenada de la Broa | train | +31.3 % | +10.1 % | +4.1 % | −0.4 % |
| Zapata: oeste de la península | val | +33.4 % | +6.0 % | −2.7 % | +0.2 % |
| Zapata: costa sur y bahía de Cochinos | test | +28.5 % | +14.9 % | +8.5 % | −0.2 % |
| Norte: cayos de Santa María y Caguanes | train | +15.1 % | +3.2 % | +5.7 % | +0.3 % |
| Norte: Gran Humedal del Norte | train | +9.1 % | −4.2 % | +2.8 % | +1.4 % |
| Norte: Jardines del Rey | test | +27.1 % | +17.9 % | +23.8 % | +12.9 % |
| All | | +22.8 % | +6.5 % | +5.1 % | +0.8 % |

### Gain and loss, all zones

| Version | Seasons | Gain (ha) | Loss (ha) | Net | GMW gain (ha) | GMW loss (ha) | GMW net | Change where GMW has none (ha) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| fixed | 2017-18 → 2024-25 | 26,211 | 9,111 | +22.8 % | 4,610 | 4,126 | +0.8 % | 32,392 |
| calibrated | 2017-18 → 2024-25 | 18,579 | 13,579 | +6.5 % | 4,610 | 4,126 | +0.8 % | 29,359 |
| regional | 2017-18 → 2024-25 | 18,366 | 14,354 | +5.1 % | 4,610 | 4,126 | +0.8 % | 29,748 |

### What it means

- **The maps as they are would report a false expansion**: +22.8 % of mangrove (+30.6 % in Zapata, the zone GMW
  says is stable). That is the drift of step 1, not change.
- **The calibration removes most of that drift** in the net trend: +6.5 % with one threshold per season, +5.1 %
  per region. Zapata, the control, goes from +30.6 % to +4.3 % (regional). It does not remove all of it, because
  the drift is not the same in every zone: in the test zone of Zapata, which the calibration never saw, +8.5 %
  remains.
- **Jardines del Rey is the only zone where GMW sees real gain (+12.9 %, the recovery after Irma), and it is also
  the zone where every version finds the largest gain**: the direction of the change is right where there is one.
- **At the level of the pixel, the raw change is mostly noise**: whatever the version, ~33,000 ha change
  between 2017-18 and 2024-25, four times GMW's ~8,700 ha, and ~29,000 ha of them change where GMW sees no change at
  all. Gain and loss are each large and largely cancel out. The calibration moves the balance between them, not
  their size: that is the job of the filters of step 3, which keep a change only when the probability is clearly on
  each side and the pixel stays in its new state.

Step 3 carries the calibrated and regional versions forward and chooses between them on the train and val zones, by
how close they bring Zapata to stable.

## Step 3: filters of false change

Each pixel has, in each season, an evidence of mangrove: the log-odds of its probability against the season's
threshold, `L = logit(p) − logit(threshold − 0.5)`, positive where the map says mangrove and the larger the clearer
(the half percent keeps pixels from sitting exactly on the threshold, as the probabilities are stored in whole
percent). Two filters turn the three seasons' evidence into a state per season:

- **margin (δ)**: a season changes the state only when the evidence is clear on both sides of the change,
  |L| ≥ δ in the season before and in the season after; an unclear season keeps the state it had.
- **HMM (ε)**: a hidden Markov model with two states, mangrove and not, that changes state from one season to the
  next with probability ε; the evidence of each season is its likelihood ratio, exp(L). Viterbi gives the most
  likely sequence of states of each pixel. A change is kept only when the evidence of the seasons after it outweighs
  log((1 − ε)/ε): one unclear season, or a flip that flips back, does not make one.

With δ = 0 or ε = 0.5 both are the raw change of step 2, which the script checks it reproduces.

**Choice, on the train and val zones only.** For each version of step 2 and each filter, the parameter is the one
whose change 2017-18 → 2024-25 agrees best with GMW's 2018 → 2025, by F1 of the changed pixels (a gain matching a
gain, a loss a loss). The recommended combination is chosen among the calibrated versions by that F1 to two decimals
(the three versions differ only in the third: 0.130–0.131), and on a tie by the net change nearest to GMW's. The
fixed version stays as the reference. The test zones take no part in any choice.

| Version | Filter | Parameter | Change F1 (train+val) | Net (train+val) | GMW net | Change where GMW has none |
|---|---|---|---:|---:|---:|---:|
| fixed | margin | δ = 0.5 | 0.112 | +13.0 % | +0.5 % | 15,191 ha |
| fixed | HMM | ε = 0.2 | 0.131 | +9.8 % | +0.5 % | 8,972 ha |
| calibrated | margin | δ = 0.5 | 0.112 | +3.7 % | +0.5 % | 14,138 ha |
| calibrated | HMM | ε = 0.2 | 0.130 | +3.5 % | +0.5 % | 7,738 ha |
| regional | margin | δ = 0.5 | 0.116 | +2.8 % | +0.5 % | 14,139 ha |
| **regional** | **HMM** | **ε = 0.2** | **0.131** | **+2.8 %** | +0.5 % | **7,581 ha** |

The HMM beats the margin filter in every version: using the three seasons together removes twice as much false
change for the same agreement with GMW. The calibration matters for the trend, not for the F1: with the fixed
threshold the filtered maps still grow +9.8 %.

### Result: regional thresholds + HMM (ε = 0.2), all zones

| Zone | Split | 2017-18 → 2024-25 raw | Filtered | GMW 2018 → 2025 |
|---|---|---:|---:|---:|
| Zapata: ensenada de la Broa | train | +4.1 % | +2.3 % | −0.4 % |
| Zapata: oeste de la península | val | −2.7 % | −0.9 % | +0.2 % |
| Zapata: costa sur y bahía de Cochinos | test | +8.5 % | **+3.0 %** | −0.2 % |
| Norte: cayos de Santa María y Caguanes | train | +5.7 % | +4.8 % | +0.3 % |
| Norte: Gran Humedal del Norte | train | +2.8 % | +4.5 % | +1.4 % |
| Norte: Jardines del Rey | test | +23.8 % | **+12.2 %** | +12.9 % |
| **Ciénaga de Zapata** | | +4.3 % | **+1.9 %** | −0.2 % |
| **Norte** | | +6.3 % | **+5.8 %** | +2.0 % |
| **All** | | +5.1 % | **+3.4 %** | +0.8 % |

Over all zones, the change where GMW sees none falls from 29,748 ha to 9,306 ha (−69 %), and gain plus loss from
32,720 ha to 10,810 ha, near GMW's own 8,736 ha.

### What it means

- **The filter does its job**: two thirds of the false change are gone, and Zapata, the control, goes from +30.6 %
  (step 2, maps as they are) to +1.9 % (+3.0 % in its test zone, which no choice saw). The plan's check, that
  Zapata comes out almost stable, holds approximately; ~2 points of the season drift remain.
- **Jardines del Rey, the one zone where GMW sees real change, is measured right in the test**: +12.2 % against
  GMW's +12.9 %, on blocks that took no part in training, tuning, calibration or the choice of filter.
- **But the timing differs from GMW's.** In Jardines del Rey GMW sees −4.3 % between 2018 and 2020 and +18.1 %
  between 2020 and 2025; the filtered maps put the gain between 2017-18 and 2019-20 (+12.0 %) and almost nothing
  after (+0.1 %). The cayos of the north show the same (+5.8 % then −0.9 %, GMW −7.9 % then +9.0 %). One reading,
  to check with the images and not a result: the 2017-18 composite (November 2017 to April 2018) sees the mangrove
  of the north weeks after Irma, defoliated, which the model reads as no mangrove, and the recovery of the canopy by
  2019-20 as a gain; GMW 2018, from a different method and a whole year of data, may not see that dip. Zapata,
  away from Irma, shows no such jump. **Step 4 checks it: it is in good part leftover haze and cloud in the 2017-18
  composite of the north, not only Irma.**
- **Pixel by pixel, agreement with GMW's change stays low** (F1 0.12): only ~1 in 6 of our changed pixels is also a
  change in GMW. Part of that is GMW's own noise (step 1), part ours. The trend by zone is reliable; the place of
  each changed pixel is not, and the change map should be read as such.

Step 4 writes the maps of the three moments and the change map with this combination.

## Step 4: maps, change table and figures

`scripts/evolution_maps.py` decodes every block with the recommended combination (regional thresholds, HMM with
ε = 0.2) and writes `data/processed/change/unet/<block>.tif`: the filtered mangrove of each season (bands 1–3) and
the change from 2017-18 to 2024-25 (band 4: stable without mangrove, stable mangrove, gain, loss). The change table of
the plan is `reports/tables/evolution_by_zone.csv`; its totals match step 3's.

| Region | 2017-18 (ha) | 2019-20 (ha) | 2024-25 (ha) | Net 2017-18 → 2024-25 | GMW 2018 → 2025 |
|---|---:|---:|---:|---:|---:|
| Ciénaga de Zapata | 45,963 | 46,778 | 46,828 | +1.9 % | −0.2 % |
| Norte de Sancti Spíritus y Ciego de Ávila | 29,837 | 31,249 | 31,562 | +5.8 % | +2.0 % |
| All | 75,800 | 78,028 | 78,390 | +3.4 % | +0.8 % |

Figures:

- `reports/figures/evolution_maps.png`: for one block of each zone, the one with the most change, the filtered
  mangrove of the three moments, our change map and GMW's from 2018 to 2025.
- `reports/figures/evolution_by_zone.png`: net change by zone, maps as they are against calibrated and filtered
  against GMW.
- `reports/figures/evolution_irma.png`: a 2.6 km window of Jardines del Rey (17QQE_r00_c04, test), where the
  filtered maps gain most between 2017-18 and 2019-20: the composite in false colour, NDVI, the U-Net's probability and
  GMW, in each season.

Colours: stable mangrove aqua, gain blue, loss orange, no mangrove light gray, not comparable white; never green
against red, which colour-blind readers cannot tell apart.

### Check of the timing: Irma, or the 2017-18 composite?

Step 3 found the gain of the north between 2017-18 and 2019-20, where GMW puts it between 2020 and 2025, and read it
as the canopy defoliated by Irma. `reports/tables/evolution_irma.csv` checks that reading on the pixels the filtered
maps gain between 2017-18 and 2019-20, against the stable mangrove (mangrove in every season):

| Region | Gain 2017-18 → 2019-20 | Already mangrove in GMW 2018 | NDVI of the gain (17-18 / 19-20 / 24-25) | NDVI of stable mangrove | Hazy or cloudy in the composite (17-18 / 19-20 / 24-25) |
|---|---:|---:|---|---|---|
| Ciénaga de Zapata | 1,901 ha | 30 % | 0.66 / 0.74 / 0.78 | 0.80 / 0.83 / 0.83 | 2.2 / 0.3 / 0.5 % |
| Norte | 3,177 ha | 66 % | 0.37 / 0.66 / 0.84 | 0.57 / 0.70 / 0.81 | **27.5** / 2.8 / 2.6 % |

"Hazy or cloudy": blue reflectance above 0.08 (mangrove canopy reflects ~0.02 in blue; leftover cloud and haze raise
it, a canopy that lost its leaves does not).

- In the north, two thirds of the "gain" is mangrove that GMW already mapped in 2018: the model did not see as
  mangrove, in 2017-18, mangrove that was there. Something in the 2017-18 composite of the north hides it.
- **More than a quarter of those pixels are hazy or cloudy in the 2017-18 composite**, against ~3 % in the later
  seasons and ~2 % in Zapata; the window of `evolution_irma.png` shows the leftover clouds. Even the stable mangrove
  of the north is darker and hazier in 2017-18 (NDVI 0.57 against 0.81 in 2024-25; Zapata's stays at 0.80–0.83).
- So the jump of the north in 2017-18 → 2019-20 is in good part the quality of that composite (fewer clear dates,
  3 against 4, and leftover haze), and only possibly the defoliation by Irma: the two act on the same pixels in the
  same direction, and these composites cannot separate them. **The +5.8 % of the north from 2017-18 is not a
  measured recovery after Irma**; from 2019-20 to 2024-25, with clean composites, the north changes +1.0 % (GMW
  +4.8 %).

### Limitations

- The trend by zone follows GMW once calibrated and filtered; the exact place of each changed pixel does not (change
  F1 0.12 against GMW, step 3).
- About 2 points of the season drift remain in Zapata (+1.9 % against GMW's −0.2 %), the control.
- The 2017-18 composite of the north is hazier than the others; the change that starts there is uncertain (see the
  sensitivity below).
- GMW is a map, not the ground: agreeing with its change is not accuracy, and GMW has its own year-to-year noise.

## Sensitivity: an HMM that ignores hazy seasons

To test how much of the change comes from the haze of the 2017-18 composite, `scripts/evolution_filters.py` also
runs **hmm_haze**: the same HMM, with no evidence from a season where the pixel looks hazy or cloudy
(`mangrove.evolution.hazy`, blue > 0.08), whose state there comes from the other seasons. It is chosen the same way,
on train and val, and keeps ε = 0.2. By the rule of step 3 (change F1 against GMW on train and val) it does not
replace the plain HMM: its F1 is 0.120 against 0.131. Regional thresholds, ε = 0.2:

| | HMM | HMM ignoring haze | GMW |
|---|---:|---:|---:|
| Zapata, 2017-18 → 2024-25 | +1.9 % | +1.9 % | −0.2 % |
| Norte, 2017-18 → 2019-20 | +4.7 % | +2.5 % | −2.7 % |
| Norte, 2017-18 → 2024-25 | +5.8 % | **+3.1 %** | +2.0 % |
| Jardines del Rey (test), 2017-18 → 2024-25 | +12.2 % | **+2.2 %** | +12.9 % |
| Jardines del Rey (test), 2019-20 → 2024-25 | +0.1 % | −0.3 % | +18.1 % |
| All, 2017-18 → 2024-25 | +3.4 % | +2.4 % | +0.8 % |
| Change where GMW has none, all | 9,306 ha | 8,279 ha | |

What it shows:

- **Zapata does not move**: its composites are clean, so its result (+1.9 %, almost stable) does not depend on how
  haze is handled. The control holds either way.
- **The north's change since 2017-18 roughly halves** (+5.8 % → +3.1 %), nearer GMW's +2.0 %: about half of it was
  the haze of the 2017-18 composite.
- **The match in Jardines del Rey was mostly haze**: without the hazy pixels its gain falls from +12.2 % to +2.2 %.
  The gain GMW sees there is between 2020 and 2025 (+18.1 %), and neither version sees it then. In 2019-20 the U-Net
  already maps there 74 % more mangrove than GMW (step 1): either GMW catches up by 2025 with mangrove the U-Net
  already saw, or the U-Net overestimates; these data cannot tell. The agreement of step 3 in that zone should not be
  claimed as a measured recovery.
- The F1 against GMW falls because part of the agreement between our change and GMW's came from the same hazy
  start; a lower F1 here is not a worse map. The rule chose the plain HMM before this was known, and the maps and
  tables of step 4 keep it; this section is what to read alongside them.
