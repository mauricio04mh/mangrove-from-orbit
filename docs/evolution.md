# Stage 5: evolution of the mangrove

Goal (lineas-de-trabajo.pdf, stage 5): measure where the mangrove gained, lost or recovered between 2017-18 (right
after hurricane Irma, September 2017), 2019-20 and 2024-25, by zone, and compare the trend with GMW v4.1. Zapata,
almost stable in GMW (−0.2 % between 2018 and 2025), is the control: a sound change map must find it almost stable.

Steps:

1. **Temporal transfer** (`scripts/evolution_transfer.py`): are the maps of every season as good as the one of the
   season the models learnt from? And what change does GMW itself see? (this page, below)
2. Raw change: cross the maps pixel by pixel into stable, gain and loss.
3. Filter false changes: high probability on both sides of a change, and an HMM decoded with Viterbi.
4. Change tables by zone, compared with the GMW trend, and the maps.

## Run

After mapping every season with both models (`scripts/unet_predict.py --season ...`,
`scripts/rf_predict.py --season ...`):

    python scripts/evolution_transfer.py

It takes a few seconds and writes `reports/tables/evolution_transfer.csv` and
`reports/tables/evolution_gmw_change.csv` (columns described in the script's docstring).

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
