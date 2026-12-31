# PolarWatch: Sea Ice Mapping and Polar Bear Habitat Modeling

Polar bears hunt from sea ice. PolarWatch uses deep learning to map that ice from satellite images and to show which sea areas resemble places where tracked bears have been.

**Live app:** https://polarwatch-icemapping-habitat-suitability.streamlit.app/

## What the app does

| Tab | What you see |
|---|---|
| Ice map | Labels each pixel of a satellite image as open water, partial ice, solid ice or land |
| Ice trends | Arctic sea ice extent for any month, year by year |
| Habitat model | Relative habitat suitability for a chosen month and year |
| Bear locations | Where collared polar bears were, by season and period |
| How it works | Method, scores and limitations |

## 1. Sea ice segmentation

- **Data:** 3,392 Sentinel-2 false-color image patches of Hudson Bay with masks based on weekly ice charts (2016 to 2018)
- **Split:** by week, so test weeks are never seen in training (2,464 train, 333 validation, 595 test)
- **Model:** U-Net with a ResNet34 encoder, 320 px input, cross-entropy + Dice loss, AdamW, cosine learning rate schedule
- **Comparison:** SegFormer (mit_b2) transformer on the same split

| Test IoU | U-Net (ResNet34) | SegFormer (mit_b2) |
|---|---|---|
| Open water | 0.81 | 0.80 |
| Partial ice | 0.59 | 0.55 |
| Solid ice | 0.90 | 0.90 |
| Land | 0.85 | 0.85 |
| **Mean (water, partial, solid)** | **0.768** | 0.747 |

The two models tied on validation (0.751 and 0.754). The app uses the U-Net.

## 2. Habitat suitability model

- **Task:** tell apart places where collared bears were from random points in the same region
- **Inputs:** ice at the location, ice around it, distance to the ice edge, distance to coast, season, and change in ice since the previous month
- **Model:** neural network (64-64-32), average of 3 training runs
- **Split:** trained on 1985 to 2006, tested on 2007 to 2016

| Model | Test AUC |
|---|---|
| Neural network | 0.846 |
| Random Forest | 0.843 |
| Distance to coast and season only | 0.766 |

The ice inputs add real value, but much of the score comes from location.

## Limitations

- The segmentation model has only been tested on Hudson Bay false-color images.
- It can mistake smooth, snow-covered ice near the coast for land.
- Partial ice is the hardest class, and the weekly ice charts used as labels are coarse.
- The habitat model uses only collared adult females in the Beaufort and Chukchi Seas, so it partly reflects where bears were tracked.
- Habitat scores are relative. They are not the chance of seeing a bear.

## Run it locally

Use Python 3.12 or 3.13. The commands below are for Windows.

```
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The segmentation weights download from [Hugging Face](https://huggingface.co/harshini1711/polarwatch) on first use.

## Data sources

- [Arctic sea ice image masking](https://www.kaggle.com/datasets/alexandersylvester/arctic-sea-ice-image-masking) (Kaggle)
- [NSIDC Sea Ice Index](https://nsidc.org/data/g02135) (G02135)
- USGS polar bear location data, Durner et al. (2019), https://doi.org/10.5066/P9ZRJ3XU