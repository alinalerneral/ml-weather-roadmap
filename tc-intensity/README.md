# How strong is this storm? Tropical cyclone intensity from satellite images

Forecasters estimate the intensity of a tropical cyclone from infrared satellite images every day, using the
[Dvorak technique](https://en.wikipedia.org/wiki/Dvorak_technique): the shape of the cloud pattern, the eye, and how cold the cloud tops are.
This project teaches a deep-learning model the same task: given **one infrared image**, which intensity class is the storm in?

| class | 1-minute wind | meaning |
|---|---|---|
| `td_ts`  | below 64 kt     | tropical depression or tropical storm |
| `cat1_2` | 64–95 kt        | Category 1–2 hurricane |
| `cat3_5` | 96 kt and above | major hurricane |

It started as a meteorology version of the fast.ai lesson 1 project *"Is it a bird?"*.

![Training images and their classes](figures/training-examples.png)

## Data

- **Images:** [HURSAT-B1](https://www.ncei.noaa.gov/products/hurricane-satellite-data), storm-centred infrared images (window channel, ~11 µm) of tropical cyclones, 2000–2015.
- **Labels:** the 1-minute maximum wind from the [IBTrACS](https://www.ncei.noaa.gov/products/international-best-track-archive) best track.
- **Processing:** 6-hourly times, tropical stage only, the satellite with the lowest view angle, brightness temperature 180 K (white) to 310 K (black), resized to 128 × 128 pixels.
- **Dataset on Kaggle:** [HURSAT tropical cyclone IR images, all basins](https://www.kaggle.com/datasets/alinalernervilu/hursat-north-atlantic-2000-2015-ir-images), about 30,000 labelled images.

| split | storms | td_ts | cat1_2 | cat3_5 |
|---|---|---|---|---|
| train | Atlantic 2000–2009 + all other basins 2000–2015 | 6,000 (of about 20,000) | 5,473 | 3,180 |
| validation | Atlantic 2010–2012 | 906 | 304 | 64 |
| test | Atlantic 2013–2015 | 451 | 102 | 31 |

Each storm is in only one split, so the model is always judged on storms it has never seen.
Weak storms are reduced to 6,000 in training; validation and test keep the real Atlantic mix.

## Method

[fastai](https://docs.fast.ai/), as in the course:

- `resnet50` pretrained on ordinary photos, fine-tuned for 9 epochs on a free Kaggle GPU (about 12 minutes).
- **Class weights**, so mistakes on rare major hurricanes cost more.
- **Augmentation:** rotations up to 180° (a storm has no "up") and flips (so the model ignores the spin direction and works for both hemispheres).
  No brightness changes, because in these images brightness *is* temperature.
- Settings chosen on the validation set only. The test set was used once, at the end.

## Results (Atlantic test seasons 2013–2015)

| | first model (Atlantic only, `resnet34`) | final model (all basins, `resnet50`) |
|---|---|---|
| accuracy | 82.5% | **88.2%** |
| balanced accuracy | 67% | **76%** |
| major hurricanes recognised (`cat3_5` recall) | 45% (14 of 31) | **71%** (22 of 31) |
| when it says "major", it's right (`cat3_5` precision) | 50% | **73%** |

Always answering `td_ts` would give 77% accuracy but only 33% balanced accuracy, so **balanced accuracy** is the number to watch.

<img src="figures/confusion-matrix-test.png" width="380" alt="Confusion matrix on the test set">

- **Almost all mistakes are between neighbouring classes.** Only one major hurricane was called a tropical storm.
- **Category 1–2 is the hardest class.** A 65 kt hurricane and a 60 kt tropical storm look almost the same in an infrared image.
- **The mistakes are ones a forecaster could make too:** storms close to a class limit, small hurricanes without a visible eye, or storms with their clouds sheared to one side.

![The test images where the model was most confidently wrong](figures/test-mistakes.png)

One storm through its life: the model's probabilities (colours) follow the best-track wind (black line) across the class limits (dashed).

![Hurricane Igor 2010](figures/igor-2010.png)

## Limitations

- The test set has only **31 major-hurricane images from 4 storms**, so "71%" really means somewhere around 55–85%.
- Several things changed between the first and the final model (more basins, a bigger model, flips), so the gain can't be attributed to any one of them.
- Three classes hide a lot: a 96 kt and a 150 kt storm are both `cat3_5`.

## Notebooks

| notebook | what it does |
|---|---|
| [`01-data-preparation.ipynb`](notebooks/01-data-preparation.ipynb) | downloads HURSAT and IBTrACS for one ocean basin, makes the PNG images and `labels.csv` |
| [`02-training.ipynb`](notebooks/02-training.ipynb) | combines the basins, trains and evaluates the model, shows the mistakes |
| [`03-new-storms.ipynb`](notebooks/03-new-storms.ipynb) | tests the model on recent storms (2024–2025) seen by GOES-16 and GOES-19, satellites it never saw |

### Running the notebooks

The notebooks were developed on [Kaggle](https://www.kaggle.com/), which gives a free GPU and has fastai already installed.

- **`01` and `02` are written for Kaggle.** They read and write the folders `/kaggle/input` and `/kaggle/working`.
  To run them elsewhere, change those paths at the top. The data notebook needs internet access and takes about one hour per basin; training needs a GPU.
- **`03` runs on Kaggle or on your own computer**, without a GPU. Download the trained model (`hurricane_classifier_basins.pkl`) from the training notebook's output on Kaggle,
  put it in `models/`, and create the environment with `conda env create -f environment.yml`.
  It uses Python 3.13 like Kaggle, because a model saved with one Python version may not load in an older one.

The trained model (about 100 MB) and the image data are not stored in git: the data is on Kaggle (link above).

## Next steps

- Predict the **wind speed itself** (regression) instead of three classes, and compare the error in knots with what forecasters achieve.
- Use several images in a row, so the model sees how the storm develops.

## Acknowledgements

All data comes from NOAA's National Centers for Environmental Information (NCEI) and NOAA Open Data on AWS (GOES).

- Knapp, K. R., and J. P. Kossin, 2007: New global tropical cyclone data set from ISCCP B1 geostationary satellite observations. *Journal of Applied Remote Sensing*, 1, 013505.
- Knapp, K. R., M. C. Kruk, D. H. Levinson, H. J. Diamond, and C. J. Neumann, 2010: The International Best Track Archive for Climate Stewardship (IBTrACS). *Bulletin of the American Meteorological Society*, 91, 363–376.
- Course: [Practical Deep Learning for Coders](https://course.fast.ai/), fast.ai.
