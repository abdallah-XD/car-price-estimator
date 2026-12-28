# Used car price estimator

Estimates the selling price of a used car and gives a range with it. Asked for a range that holds the real price nine times out of ten, it held 90.7% of the prices of cars it had never seen.

![The page with an estimate, its range and similar cars](docs/page.png)

## Results

3,577 different listings from CarDekho, every one priced by a model that did not see it. Five-fold cross-validation, repeated three times.

| | R² | Median error | Within 20% of the real price |
|---|---:|---:|---:|
| Usual price of the model at its age | 0.51 | 16.9% | 57% |
| Linear model on the log price | 0.78 | 14.2% | 63% |
| Boosted trees | 0.82 | 14.2% | 65% |
| **Average of the last two** | 0.81 | **13.8%** | **65%** |

The average is the one used. The trees have a slightly higher R², which a few very expensive cars decide, while the average is closer on the ordinary ones.

| Age of the car | Cars | Real price inside the 90% range | How far the range goes up |
|---|---:|---:|---:|
| Up to 5 years | 1,131 | 91.0% | 37% |
| 6 to 10 years | 1,536 | 90.7% | 48% |
| Older | 910 | 90.3% | 66% |

![Estimated and real prices of 716 unseen cars](reports/estimates.png)

## The mistake this project avoids

The file has 4,340 rows, and 763 of them are copies of another row. Split it as it comes, and the same car sits in both the training and the test part. The same model then scores an R² of 0.92 instead of 0.83, averaged over five splits. The copies are removed before anything else here.

## Run it

```bash
pip install -r requirements.txt
uvicorn car_price.api:app          # then open http://127.0.0.1:8000
python -m car_price.evaluate       # measures everything again
```

```bash
pip install -r requirements-dev.txt
python -m pytest
```

There is no saved model. Learning from the listings takes about three seconds when the service starts.

## How it works

1. **Names become features.** `Hyundai Verna 1.6 SX` turns into a brand, a model, an engine size and trim words, because the trim explains a large part of the price.
2. **Prices are learned as logarithms**, so an error counts as a share of the price and cheap cars matter as much as expensive ones.
3. **Two models are averaged**: LightGBM, and a ridge regression with one weight for every brand, model and trim word.
4. **The range is conformal.** The errors on held-out cars of the same age group are sorted, and the range is made as wide as the one that covered nine out of ten. Nothing is assumed about the shape of the errors.
5. **It says no** to a brand that is not among the listings.

## Limits

- These are prices from listings in India up to 2020. The estimates do not fit another market or today's prices.
- Condition, accidents, service history and city are not in the data, and they are a good part of the remaining error.
- Luxury brands have few listings: 31 Audi, 25 BMW and 21 Mercedes-Benz cars.

The listings are the public [CarDekho dataset on Kaggle](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho) and belong to their owners. The code is under the MIT licence.

Made by [Abdallah El-Mallah](https://github.com/abdallah-XD).
