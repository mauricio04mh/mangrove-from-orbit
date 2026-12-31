# Stage 5: evolution of the mangrove

Goal (lineas-de-trabajo.pdf, stage 5): measure where the mangrove gained or lost between 2017-18 (right after
hurricane Irma, September 2017), 2019-20 and 2024-25, by zone, and compare the trend with GMW v4.1's. Zapata, almost
stable in GMW (−0.2 % between 2018 and 2025), is the control: a sound change map must find it almost stable.

The maps are the U-Net's (stage 4, `docs/unet.md`) with **calibrated probabilities** (`scripts/unet_calibrate.py`:
Platt scaling on val; on that scale the map's 77 % threshold is 41 %). The HMM of step 3 reads the probability as a
probability, so the calibration matters; the map itself (band 2) is the same as before.

Steps:

1. **Temporal transfer** (`scripts/evolution_transfer.py`): are the maps of every season as good as the one of the
   season the model learnt from, and what change does GMW itself see?
2. **Raw change** (`scripts/evolution_change.py`): cross the maps pixel by pixel into stable, gain and loss, with the
   model's threshold and with a threshold per season that takes out the drift found in step 1.
3. **Filters of false change** (`scripts/evolution_filters.py`, `src/mangrove/change.py`): clear probability on both
   sides of a change, and an HMM decoded with Viterbi.
4. **Maps and tables** (`scripts/evolution_maps.py`): the maps of the three moments, the change map, the change
   table by zone with 95 % intervals, mosaics by region, the figures, and a check of when the change happens.
5. **Sensitivity** (`scripts/evolution_sensitivity.py`): the same table with the neighbouring choices of step 3, to
   see which conclusions hang on the choice.

## Run

After training, calibrating and mapping every season with the U-Net (`scripts/unet_train.py`,
`scripts/unet_calibrate.py`, `scripts/unet_predict.py --season ...`; the Random Forest's maps are optional, only for
the comparison of step 1):

    python scripts/evolution_transfer.py   # seconds
    python scripts/evolution_change.py     # seconds
    python scripts/evolution_filters.py    # several minutes
    python scripts/evolution_maps.py       # a minute
    python scripts/evolution_sensitivity.py  # a few minutes
    python -m unittest discover tests      # tests of mangrove.change

Tables in `reports/tables/evolution_*.csv`, figures in `reports/figures/evolution_*.png`, per-block change files in
`data/processed/change/unet/` and one mosaic per region in `data/processed/change/unet_mosaic/` (not in git). Columns,
bands and figures are described in each script's docstring.

Comparable pixels (`mangrove.evolution`): counted once, with inputs in every season of the U-Net's maps and at least
2 clear dates in every composite; 96.8 % of the counted pixels. Every table uses the same pixels.

## Step 1: temporal transfer

Each season's map is compared pixel by pixel with GMW v4.1 of its year (2017-18 with GMW 2018, 2019-20 with 2020,
2024-25 with 2025). GMW is made the same way every year, so a change in agreement with it from one season to another is
the model's doing, not the mangrove's.

### What GMW sees (the trend to compare with)

| Region | GMW 2018 (ha) | GMW 2025 (ha) | Gain (ha) | Loss (ha) | Net |
|---|---:|---:|---:|---:|---:|
| Ciénaga de Zapata | 35,682 | 35,607 | 1,987 | 2,062 | −0.2 % |
| Norte de Sancti Spíritus y Ciego de Ávila | 27,615 | 28,174 | 2,623 | 2,064 | +2.0 % |
| All | 63,297 | 63,781 | 4,610 | 4,126 | +0.8 % |

The net change is small everywhere but Jardines del Rey (test zone, +12.9 %). Even GMW moves ~7 % of its pixels
between 2018 and 2025 with almost no net change: part of that is GMW's own noise, so a pixel-level comparison of our
change with GMW's has a floor of disagreement.

### How each season's map agrees with GMW of its year

| Model | Season | IoU vs GMW (95 % interval) | Area vs GMW | Stable mangrove mapped | Stable non-mangrove mapped as mangrove | Best threshold |
|---|---|---|---:|---:|---:|---:|
| U-Net | 2017-18 | 0.620 (0.569–0.665) | +18.6 % | 85.1 % | 19,648 ha | 49 % |
| U-Net | 2019-20 | 0.627 (0.592–0.663) | +29.6 % | 89.7 % | 21,932 ha | 57 % |
| U-Net | 2024-25 | 0.624 (0.579–0.665) | +44.5 % | 94.6 % | 29,028 ha | 65 % |
| RF | 2017-18 | 0.568 (0.520–0.607) | +39.7 % | 87.8 % | 30,316 ha | 55 % |
| RF | 2019-20 | 0.661 (0.609–0.714) | +28.1 % | 91.8 % | 19,325 ha | 65 % |
| RF | 2024-25 | 0.624 (0.575–0.670) | +33.6 % | 90.4 % | 24,725 ha | 71 % |

"Stable" pixels are those GMW gives the same class in 2018, 2020 and 2025. The best threshold (the U-Net's on its
calibrated scale, where the model uses 41 %) is the one that would score best against GMW of that year; it is chosen
against the very map it is scored on, so it is a diagnosis, not a result.

- **The U-Net transfers in time without losing agreement**: IoU 0.620, 0.627, 0.624, intervals overlapping. The
  Random Forest loses ~0.09 in 2017-18. The U-Net is the model for stage 5.
- **But its probabilities drift upward season by season**, in almost every zone: the area over GMW goes +18.6 % →
  +29.6 % → +44.5 %, it maps more of GMW's stable non-mangrove (19.6 → 21.9 → 29.0 thousand ha), and the best
  threshold climbs 49 → 57 → 65 %. A shift of the whole season, not scattered noise, which pixel filters cannot
  remove: step 2 takes it out first.
- Overestimating GMW even in 2019-20 (+29.6 %) is expected: the U-Net learnt from the label where GMW and WorldCover
  agree; where they disagree it tends to say mangrove. What matters for change is that the overestimate is not the
  same in every season.

## Step 2: raw change

The U-Net's maps of two seasons are crossed pixel by pixel: stable, gain (no mangrove, then mangrove) and loss.
Three versions of the maps:

- **fixed**: the model's threshold, 41 % calibrated (77 % raw), in every season.
- **calibrated**: one threshold per season, so that the mapped area is the same as in 2019-20 on the calibration
  pixels: the comparable pixels of the train and val zones where GMW gives the same class in 2018, 2020 and 2025.
- **regional**: the same, with a threshold per season and region, each calibrated on the train and val zones of its
  region.

The calibration never looks at the test zones or at the pixels where GMW sees change.

| Version | Region | 2017-18 | 2019-20 | 2024-25 |
|---|---|---:|---:|---:|
| fixed | both | 41 % | 41 % | 41 % |
| calibrated | both | 38 % | 41 % | 51 % |
| regional | Ciénaga de Zapata | 27 % | 41 % | 48 % |
| regional | Norte | 46 % | 41 % | 57 % |

Net change 2017-18 → 2024-25, no filter:

| Zone | Split | Fixed | Calibrated | Regional | GMW 2018 → 2025 |
|---|---|---:|---:|---:|---:|
| Zapata: ensenada de la Broa | train | +31.2 % | +9.6 % | +4.6 % | −0.4 % |
| Zapata: oeste de la península | val | +33.3 % | +5.3 % | −2.2 % | +0.2 % |
| Zapata: costa sur y bahía de Cochinos | test | +28.5 % | +14.4 % | +8.7 % | −0.2 % |
| Norte: cayos de Santa María y Caguanes | train | +15.0 % | +2.6 % | +5.6 % | +0.3 % |
| Norte: Gran Humedal del Norte | train | +8.9 % | −5.1 % | +2.6 % | +1.4 % |
| Norte: Jardines del Rey | test | +26.9 % | +17.2 % | +23.7 % | +12.9 % |
| **Ciénaga de Zapata** | | +30.5 % | +10.6 % | +4.6 % | −0.2 % |
| **Norte** | | +12.6 % | −0.3 % | +6.2 % | +2.0 % |
| **All** | | +22.7 % | +5.8 % | +5.2 % | +0.8 % |

- **The maps as they are report a false expansion**: +22.7 % (+30.5 % in Zapata, the control). That is the drift.
- **Calibrating per season removes most of it** in the net trend, and **the drift differs by region**: one threshold
  for both leaves Zapata at +10.6 % and the north at −0.3 %; per region, +4.6 % and +6.2 %.
- **Pixel by pixel the raw change is mostly noise**: ~33,000 ha change between 2017-18 and 2024-25, four times GMW's
  ~8,700 ha, ~30,000 of them where GMW sees no change. Calibration moves the balance between gain and loss, not their
  size: that is the job of step 3.

## Step 3: filters of false change

Each pixel has, in each season, an evidence of mangrove: the log-odds of its calibrated probability against the
season's threshold, `L = logit(p) − logit(threshold − 0.5)`, positive where the map says mangrove and the larger the
clearer (the half percent keeps whole-percent probabilities off the threshold; 0 and 100 % are clipped to 0.25 and
99.75 %). Two filters turn the three seasons' evidence into a state per season:

- **margin (δ)**: a season changes the state only when the evidence is clear on both sides of the change,
  |L| ≥ δ in the season before and in the season after; an unclear season keeps the state it had.
- **HMM (ε)**: a hidden Markov model with two states that changes state from one season to the next with probability
  ε; each season's evidence is its likelihood ratio, exp(L). Viterbi gives each pixel's most likely sequence of
  states. A change is kept only when the evidence after it outweighs log((1 − ε)/ε): an unclear season, or a flip that
  flips back, does not make one.
- **HMM ignoring haze** (sensitivity, below): the same HMM with no evidence from a season where the pixel looks hazy
  or cloudy (blue reflectance above 0.08); its state there comes from the other seasons.

With δ = 0 or ε = 0.5 the filters are the raw change of step 2 (the script and `tests/test_change.py` check it, and
Viterbi against brute force). Grids: δ in {0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3}, ε in {0.5, 0.4, 0.3, 0.2, 0.15, 0.1,
0.07, 0.05, 0.03, 0.02, 0.01, 0.005, 0.001}.

### The choice, on train and val only

1. For each version and filter, the parameter whose change 2017-18 → 2024-25 agrees best with GMW's 2018 → 2025 on
   the train and val zones, by F1 of the changed pixels (a gain matching a gain, a loss a loss).
2. The recommended combination, among the calibrated and regional versions, by that F1 to two decimals, and on a tie
   by **region_gap**: the mean over the two regions of how far the net change of their train and val zones is from
   GMW's.

| Version | Filter | Parameter | Change F1 | Net (train+val) | GMW | region_gap | Change where GMW has none |
|---|---|---|---:|---:|---:|---:|---:|
| fixed | margin | δ = 0.5 | 0.112 | +10.3 % | +0.5 % | 10.30 | 12,230 ha |
| fixed | HMM | ε = 0.3 | 0.130 | +10.6 % | +0.5 % | 10.30 | 9,865 ha |
| calibrated | margin | δ = 0.5 | 0.113 | +2.5 % | +0.5 % | 5.55 | 11,303 ha |
| calibrated | HMM | ε = 0.3 | 0.129 | +3.1 % | +0.5 % | 3.05 | 8,582 ha |
| regional | margin | δ = 0.25 | 0.117 | +3.0 % | +0.5 % | 2.55 | 16,326 ha |
| **regional** | **HMM** | **ε = 0.3** | **0.131** | **+3.2 %** | +0.5 % | **2.85** | **8,656 ha** |
| calibrated | HMM ignoring haze | ε = 0.3 | 0.118 | +2.6 % | +0.5 % | 3.50 | 7,908 ha |
| regional | HMM ignoring haze | ε = 0.3 | 0.120 | +2.5 % | +0.5 % | 2.05 | 8,054 ha |

The HMM beats the margin filter in every version: using the three seasons together removes more false change for
the same or better agreement with GMW.

**How the rule came to be, for the record.** It was written before the results, as F1 alone. Two changes were made
after looking at train/val results, never at test: (a) the recommendation is limited to the calibrated versions,
because on F1 alone the fixed version tied with them while keeping the drift of step 1 (+10 %); (b) the tie-break
was first the net change pooled over both regions, which picked the calibrated version over the regional one by
0.1 points (+3.1 % against +3.2 %), with errors of opposite sign in each region cancelling out. Since step 2 had
already shown on train and val that the drift differs by region, and the plan summarizes by region, the tie-break
now compares region by region. Under the pooled tie-break, Zapata would come out at +5.6 % (+2.3 to +9.4 %), outside
GMW's −0.2 %; under this one, at +2.4 % (below).

## Step 4: maps, change table and figures

`scripts/evolution_maps.py` decodes every block with the recommended combination (**regional thresholds, HMM with
ε = 0.3**) and writes the filtered mangrove of each season and the change map 2017-18 → 2024-25, per block and as one
mosaic per region.

### The change table of the plan (`reports/tables/evolution_by_zone.csv`)

Net change 2017-18 → 2024-25 with its 95 % interval from resampling blocks (neighbouring pixels are alike, so the block
is the unit that varies), against GMW 2018 → 2025:

| Zone | Split | 2017-18 (ha) | 2024-25 (ha) | Net (95 % interval) | GMW | Ours − GMW (95 %) |
|---|---|---:|---:|---|---:|---|
| Zapata: ensenada de la Broa | train | 16,549 | 17,001 | +2.7 % (−1.1 to +7.8) | −0.4 % | −0.3 to +6.6 |
| Zapata: oeste de la península | val | 10,462 | 10,406 | −0.5 % (−10.3 to +24.0) | +0.2 % | −8.5 to +21.6 |
| Zapata: costa sur y bahía de Cochinos | test | 19,346 | 20,062 | +3.7 % (−1.0 to +7.8) | −0.2 % | −1.1 to +7.4 |
| Norte: cayos de Santa María y Caguanes | train | 7,250 | 7,629 | +5.2 % (+0.9 to +13.3) | +0.3 % | −4.8 to +12.2 |
| Norte: Gran Humedal del Norte | train | 17,468 | 18,357 | +5.1 % (−8.5 to +24.8) | +1.4 % | −6.6 to +19.9 |
| Norte: Jardines del Rey | test | 3,695 | 4,185 | +13.3 % (+4.8 to +38.1) | +12.9 % | −11.2 to +15.3 |
| **Ciénaga de Zapata** | | 46,357 | 47,469 | **+2.4 % (−1.5 to +6.4)** | −0.2 % | −1.2 to +6.4 |
| **Norte** | | 29,917 | 31,819 | **+6.4 % (−2.7 to +18.4)** | +2.0 % | −2.7 to +13.8 |
| **All** | | 76,274 | 79,289 | **+4.0 % (−0.6 to +8.9)** | +0.8 % | −0.4 to +7.2 |

By period (regions):

| Region | 2017-18 → 2019-20 | GMW 2018 → 2020 | 2019-20 → 2024-25 | GMW 2020 → 2025 |
|---|---|---:|---|---:|
| Ciénaga de Zapata | +1.6 % (−2.1 to +5.5) | +0.1 % | +0.8 % (−1.4 to +2.7) | −0.3 % |
| Norte | +4.9 % (−3.9 to +16.5) | −2.7 % | +1.4 % (−1.3 to +3.3) | +4.8 % |

Over all zones the filter cuts the change where GMW sees none from 29,868 ha (no filter, regional thresholds) to
10,748 ha (−64 %), and gain plus loss from ~32,800 ha to ~12,400 ha.

**Groups of few blocks.** The interval resamples blocks, so with 2 or 3 blocks it has almost nothing to resample and
comes out too narrow or too wide by chance. The table marks them (`few_blocks`, fewer than 4 blocks: the Jardines del
Rey test zone, 3 blocks, and its buffer, 2) and the figure labels every bar with its number of blocks; their intervals
are indicative only.

### The north: read 2019-20 → 2024-25

The 2017-18 composite of the north is hazy (next sections), so for the north the period to read is 2019-20 → 2024-25,
between two clean composites; 2017-18 → 2024-25 stays as a reference. Zapata's composites are clean in all three
seasons, and both periods hold for it. Net change 2019-20 → 2024-25 against GMW 2020 → 2025:

| Zone | Split | Blocks | Net (95 % interval) | GMW | Ours − GMW (95 %) |
|---|---|---:|---|---:|---|
| Zapata: ensenada de la Broa | train | 10 | +0.2 % (−1.9 to +3.0) | −0.3 % | −1.0 to +1.7 |
| Zapata: oeste de la península | val | 8 | +1.4 % (−7.2 to +7.4) | +1.2 % | −8.3 to +6.3 |
| Zapata: costa sur y bahía de Cochinos | test | 10 | +0.9 % (−1.0 to +2.5) | −1.4 % | −0.9 to +5.3 |
| Norte: cayos de Santa María y Caguanes | train | 7 | −1.0 % (−2.3 to 0.0) | +9.0 % | **−16.5 to −5.0** |
| Norte: Gran Humedal del Norte | train | 9 | +3.0 % (−1.4 to +5.2) | +1.6 % | −5.5 to +6.0 |
| Norte: Jardines del Rey | test | 3 (few) | +0.3 % (−2.1 to +3.5) | +18.1 % | **−20.5 to −14.6** |
| Norte: Jardines del Rey | buffer | 2 (few) | −2.1 % (−3.3 to −0.8) | +11.4 % | **−17.9 to −8.5** |
| **Ciénaga de Zapata** | | 28 | **+0.8 % (−1.4 to +2.7)** | −0.3 % | −1.0 to +2.9 |
| **Norte** | | 21 | **+1.4 % (−1.3 to +3.3)** | +4.8 % | −9.8 to +1.4 |
| **All** | | 49 | **+1.0 % (−0.7 to +2.5)** | +1.9 % | −3.5 to +1.4 |

- **Zapata is stable in both, and in agreement**: +0.8 % against −0.3 %, a difference well inside 0.
- **In the north the U-Net sees no change where GMW sees a gain**: in the cayos (+9.0 % in GMW) and in Jardines del
  Rey (+18.1 % and +11.4 %) the filtered maps stay between −2.1 % and +0.3 %, and the difference excludes 0 with every combination
  of the sensitivity check below. The Gran Humedal, where GMW is also nearly stable, agrees. Over the whole north the
  net change (+1.4 %) is below GMW's (+4.8 %); the difference reaches 0 only at its upper end.
- These are the zones where the U-Net already mapped much more mangrove than GMW in 2019-20 (step 1; +74 % in
  Jardines del Rey). Two readings fit: GMW adds by 2025 mangrove the U-Net already saw in 2019-20, or the U-Net
  overestimates in 2019-20 and misses a real gain. Comparing with GMW cannot tell them apart; only labelled samples of
  the change (photo-interpretation of the 2019 and 2025 imagery) can.

### What it means

- **Over 2017-18 → 2024-25 the trend agrees with GMW within its uncertainty in every zone and region** but the 2
  buffer blocks of Jardines del Rey (+9.6 % against GMW's −4.8 %; difference +2.5 to +31.0): no other interval of the
  difference excludes 0. In the north that agreement starts from a hazy composite; over the clean period 2019-20 →
  2024-25 (previous section) the cayos and Jardines del Rey disagree with GMW.
- **Zapata, the control, comes out almost stable**: +2.4 % (−1.5 to +6.4 %) against GMW's −0.2 %, and its test zone,
  which no choice saw, +3.7 % (−1.0 to +7.8 %). About 2–4 points of the season drift remain, within the interval.
- **The resolution is limited**: with these blocks a change smaller than ~±4 % in Zapata, or ~±10 % in the north, is
  not distinguishable from no change. The intervals are part of the result: the table should be read with them.
- **The timing in the north disagrees with GMW's, beyond the uncertainty**: in the cayos and in Jardines del Rey
  (train, test and buffer) our gain falls in 2017-18 → 2019-20 and GMW's in 2020 → 2025, and the interval of the
  difference excludes 0 in both periods (Jardines del Rey test: +12.9 % against GMW's −4.3 %, then +0.3 % against
  +18.1 %). The next section shows that most of our early gain is haze in the 2017-18 composite. GMW's late gain in
  Jardines del Rey is where the U-Net already mapped 74 % more mangrove than GMW in 2019-20 (step 1): either GMW
  catches up by 2025 with mangrove the U-Net already saw, or the U-Net overestimates; these data cannot tell.
- **Pixel by pixel, agreement with GMW's change stays low** (change F1 0.12): only ~1 in 6 of our changed pixels is
  also a change in GMW, part of it GMW's own noise. The trend by zone is the result; the place of each changed pixel
  is not reliable.

### When does the change happen? (`reports/tables/evolution_timing.csv`)

The filtered maps put the north's change between 2017-18 and 2019-20, where GMW puts it between 2020 and 2025. A first
reading was the canopy defoliated by Irma in the 2017-18 composite. The check, on the pixels the filtered maps gain
between 2017-18 and 2019-20, against the stable mangrove (mangrove in every season):

| Region | Gain 2017-18 → 2019-20 | Already mangrove in GMW 2018 | NDVI of the gain (17-18 / 19-20 / 24-25) | NDVI of stable mangrove | Hazy or cloudy (17-18 / 19-20 / 24-25) |
|---|---:|---:|---|---|---|
| Ciénaga de Zapata | 2,147 ha | 30 % | 0.66 / 0.74 / 0.78 | 0.80 / 0.83 / 0.83 | 2.3 / 0.4 / 0.6 % |
| Norte | 3,423 ha | 65 % | 0.37 / 0.66 / 0.84 | 0.58 / 0.71 / 0.81 | **27.3** / 2.9 / 3.0 % |

"Hazy or cloudy": blue reflectance above 0.08 (mangrove canopy reflects ~0.02 in blue; leftover cloud and haze raise
it, a canopy that lost its leaves does not).

- In the north, two thirds of the "gain" is mangrove GMW already mapped in 2018: the model did not see as mangrove, in
  2017-18, mangrove that was there.
- **More than a quarter of those pixels are hazy or cloudy in the 2017-18 composite**, against ~3 % later and ~2 % in
  Zapata; `evolution_timing.png` shows the leftover clouds. Even the stable mangrove of the north is darker in
  2017-18 (NDVI 0.58 against 0.81 in 2024-25; Zapata's stays at 0.80–0.83), and its composite has fewer clear dates
  (3 against 4).
- So the north's jump of 2017-18 → 2019-20 is in good part the quality of that composite, and only possibly Irma's
  defoliation: both act on the same pixels in the same direction, and these composites cannot separate them. **The
  change of the north from 2017-18 is not a measured recovery after Irma.**

### Sensitivity: an HMM that ignores hazy seasons

Same thresholds (regional), same ε (0.3):

| | HMM | HMM ignoring haze | GMW |
|---|---:|---:|---:|
| Zapata, 2017-18 → 2024-25 | +2.4 % | +2.5 % | −0.2 % |
| Zapata test zone | +3.7 % | +3.7 % | −0.2 % |
| Norte, 2017-18 → 2024-25 | +6.4 % | **+3.5 %** | +2.0 % |
| Jardines del Rey (test) | +13.3 % | **+2.7 %** | +12.9 % |
| All | +4.0 % | +2.9 % | +0.8 % |
| Change where GMW has none, all | 10,748 ha | 9,634 ha | |

- **Zapata does not move**: its composites are clean, so the control holds however haze is handled.
- **The north's change since 2017-18 roughly halves** (+6.4 % → +3.5 %), nearer GMW's +2.0 %: about half of it was
  the haze of the 2017-18 composite.
- **The match in Jardines del Rey (+13.3 % against +12.9 %) is mostly haze**: without the hazy pixels its gain falls
  to +2.7 %, and GMW's gain there is between 2020 and 2025, when neither version sees it. It must not be claimed as a
  measured recovery.
- By the rule of step 3 the plain HMM stays (F1 0.131 against 0.120): part of the agreement between our change and
  GMW's comes from the same hazy start, so the lower F1 is not a worse map. The maps and tables of step 4 keep the
  plain HMM; this section is to be read alongside them.

### Sensitivity to the choices of step 3 (`reports/tables/evolution_sensitivity.csv`)

The 95 % intervals cover how the change varies between blocks, not how it would move with another choice. This check
decodes everything again with the neighbours of the recommended combination: ε one step either side on the grid
(0.2, 0.4), one threshold per season instead of one per region, and the HMM that ignores haze. Net change by region
(95 % interval in brackets where it matters):

| Combination | Zapata 17-18 → 24-25 | Norte 17-18 → 24-25 | All 17-18 → 24-25 | Zapata 19-20 → 24-25 | Norte 19-20 → 24-25 | All 19-20 → 24-25 |
|---|---:|---:|---:|---:|---:|---:|
| regional, HMM ε 0.2 | +1.1 % | +5.4 % | +2.8 % (+0.1 to +6.0) | −0.5 % | +0.6 % | −0.1 % |
| **regional, HMM ε 0.3 (chosen)** | **+2.4 %** | **+6.4 %** | **+4.0 %** | **+0.8 %** | **+1.4 %** | **+1.0 %** |
| regional, HMM ε 0.4 | +3.5 % | +5.9 % | +4.5 % | +2.9 % | +1.8 % | +2.5 % |
| calibrated (per season), HMM ε 0.3 | **+5.6 % (+2.4 to +9.4)** | +2.5 % | +4.3 % | +0.5 % | +2.1 % | +1.2 % |
| regional, HMM ignoring haze ε 0.3 | +2.5 % | +3.5 % | +2.9 % | +0.9 % | +1.1 % | +1.0 % |
| GMW | −0.2 % | +2.0 % | +0.8 % | −0.3 % | +4.8 % | +1.9 % |

What holds whatever the choice:

- **The maps as they are overstate the change by an order of magnitude**; every combination brings it to a few
  points.
- **Zapata is stable over 2019-20 → 2024-25** (−0.5 % to +2.9 %, against GMW's −0.3 %), and over the whole period
  with regional thresholds (+1.1 % to +3.5 %, every interval including GMW's −0.2 %).
- **The north's cayos and Jardines del Rey disagree with GMW over 2019-20 → 2024-25**: with every combination the
  U-Net sees between −5.4 % and +0.8 % there, against GMW's +9 % to +18 %, and the difference excludes 0.
- **The haze inflates the north since 2017-18**: ignoring it lowers the north from +6.4 % to +3.5 %, with the same
  thresholds and ε.

What does hang on the choice:

- **The size of the change, not its sign or its agreement with GMW**: ε moves the whole-period net change of all
  zones from +2.8 % to +4.5 %. A smaller ε is more conservative (fewer changes); at ε 0.2 the north's 2019-20 → 2024-25
  change falls below GMW's beyond the uncertainty (difference −9.5 to −0.3), as does all zones' (−4.0 to −0.1).
- **The thresholds per region**: with one threshold per season Zapata's whole-period change is +5.6 % and its interval
  excludes GMW's: the only combination that fails the control, the reason the regional thresholds were chosen
  (step 3).
- So the numbers of the change table should be quoted as "a few percent, consistent with GMW in Zapata", not as an
  exact figure: ±1–2 points come from the choice alone.

### Figures

- `evolution_regions.png`: the change map of each region, whole (each point the most frequent class of ~60–70 m).
- `evolution_maps.png`: for one block of each zone, the one with the most change, the filtered mangrove of the three
  moments, our change map and GMW's.
- `evolution_by_zone.png`: net change by zone, maps as they are, calibrated and filtered with its 95 % interval, and
  GMW, in two panels: 2017-18 → 2024-25 and 2019-20 → 2024-25 (the period to read in the north). Each zone shows its
  number of blocks, and "(pocos)" when it has fewer than 4.
- `evolution_timing.png`: a 2.6 km window of Jardines del Rey (17QQE_r00_c04, test) where the filtered maps gain most
  between 2017-18 and 2019-20: false colour, NDVI, calibrated probability and GMW, in each season.

Colours: stable mangrove aqua, gain blue, loss orange, no mangrove light gray, not comparable white; never green
against red, which colour-blind readers cannot tell apart.

## Limitations

- The trend by zone over 2017-18 → 2024-25 follows GMW within its interval (but the 2 buffer blocks of Jardines del
  Rey); its timing within the period does not in the north, and the exact place of each changed pixel does not
  either (change F1 0.12).
- Over the clean period 2019-20 → 2024-25 the U-Net sees no change in the cayos and Jardines del Rey, where GMW sees
  +9 % to +18 %. Which one is right needs labelled samples of the change; GMW alone cannot settle it.
- The exact size of the change moves ±1–2 points with the choices of step 3 (sensitivity check); the conclusions
  above do not.
- Groups of fewer than 4 blocks (Jardines del Rey test and buffer) have intervals that are indicative only.
- The resolution is a few percent in Zapata and ~10 % in the north: smaller changes cannot be told from none.
- 2–4 points of season drift remain in Zapata, within the interval.
- The 2017-18 composite of the north is hazy: the change that starts there is uncertain, and is not a measure of the
  recovery after Irma.
- The choice rule was adjusted twice after seeing train and val results (step 3); the test zones never took part.
- GMW is a map, not the ground: agreeing with its change is not accuracy, and GMW has its own year-to-year noise.
