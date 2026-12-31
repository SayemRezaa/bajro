# Bajro

**Will a storm reach this field in the next hour?**

Lightning killed 3,860 people in Bangladesh in 12 years ([Dhaka Tribune](https://www.dhakatribune.com/bangladesh/weather/413787/bangladesh-s-lightning-death-toll-remains-high-as)). Farmers and fishers in open land are the most exposed. The weather office already issues lightning forecasts, but the reports I found give no hit rate or false alarm rate. Bajro is an open test of how well free satellite images can answer the question for one place, with every score published, including the weak ones.

**This is research. Do not use it for safety decisions.**

## How it works

1. Himawari-9 photographs Asia every 10 minutes. The images are free. Cold cloud tops mean tall storms.
2. A small neural network (a U-Net with 212,000 parameters, trained on a normal CPU) looks at the last hour and draws the chance of a storm cloud arriving within 20, 40 and 60 minutes.
3. A random forest turns that into a chance of thunder, learned from airport reports.

## Results on seasons the model never saw

Only places with no storm overhead yet are scored. Trained on April and May 2023; the best version and all alarm levels were picked on 2024.

| Storm cloud arrives within 60 minutes, 2026 | Caught | False alarms |
|---|---|---|
| **Bajro** | **69%** | **40%** |
| Slide clouds along their path | 64% | 43% |
| Warn when a storm is close | 53% | 60% |

| Thunder heard at 4 airports within 60 minutes, 2025 | Ranking score (average precision) |
|---|---|
| **Bajro** (47% caught, 80% false alarms) | **0.20** |
| Slide clouds along their path | 0.13 |
| Luck | 0.05 |

Thunder is still a weak result. `check_deaths.py` replays 10 places where lightning killed people on 26 and 29 April 2026: some warning was on 40 minutes before at 9 of them, but a warning was on 57% of the time there on those days, so this proves little.

## Run it

```
pip install -r requirements.txt
python now.py 24.87 91.40        # live chance for one place (latitude, longitude)
```

To repeat everything: `python download.py YEAR` for 2023 to 2026 (about 11 GB of traffic per season, 70 MB kept), then `train.py`, `evaluate.py`, `train_thunder.py`, `check_deaths.py`. Open `page/index.html` for the replay.

## Limits

- Bangladesh north of 22.3 N only.
- It sees clouds, not lightning. A cold cloud can linger after the danger has passed.
- Images arrive about 15 minutes late.
- The thunder score uses four airports, three of them in India.

## Next

Train on more seasons, add the satellite's water vapour bands, and ask people who warn farmers which false alarm rate they could live with.

Data: Himawari-9 (JMA, through NOAA Open Data), NOAA Global Hourly, Natural Earth.
