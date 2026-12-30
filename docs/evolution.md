# Stage 5: evolution of the mangrove

Goal (lineas-de-trabajo.pdf, stage 5): measure where the mangrove gained, lost or recovered between 2017-18 (right
after hurricane Irma, September 2017), 2019-20 and 2024-25, by zone, and compare the trend with GMW v4.1. Zapata,
almost stable in GMW (−0.2 % between 2018 and 2025), is the control: a sound change map must find it almost stable.

Steps:

1. **Temporal transfer** (`scripts/evolution_transfer.py`): are the maps of every season as good as the one of the
   season the models learnt from? And what change does GMW itself see? (this page, below)
2. **Raw change** (`scripts/evolution_change.py`): cross the maps pixel by pixel into stable, gain and loss, with the
   model's threshold and with a threshold per season that takes out the drift found in step 1 (this page, below).
3. Filter false changes: high probability on both sides of a change, and an HMM decoded with Viterbi.
4. Change tables by zone, compared with the GMW trend, and the maps.

## Run

After mapping every season with both models (`scripts/unet_predict.py --season ...`,
`scripts/rf_predict.py --season ...`):

    python scripts/evolution_transfer.py
    python scripts/evolution_change.py

Each takes a few seconds. They write `reports/tables/evolution_transfer.csv`, `evolution_gmw_change.csv`,
`evolution_thresholds.csv` and `evolution_change.csv` (columns described in each script's docstring).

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
