"""Two models that see the cars differently, their average, and a range measured on cars neither of them had seen."""
import re

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

from .data import CATEGORIES, NUMBERS

WORDS = r"[a-z0-9.+]+"
AGES = [5, 10]


class Trees:
    """Boosted trees over the numbers, the categories and the common trim words."""

    def fit(self, cars: pd.DataFrame, target: np.ndarray):
        self.known = {name: pd.Index(cars[name].value_counts()[lambda count: count >= 3].index) for name in CATEGORIES}
        self.words = CountVectorizer(token_pattern=WORDS, min_df=15, binary=True).fit(cars["trim"])
        self.trees = lgb.LGBMRegressor(
            n_estimators=500, learning_rate=0.04, num_leaves=15, min_child_samples=12, subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
            reg_lambda=3, cat_smooth=5, cat_l2=5, min_data_per_group=5, n_jobs=2, random_state=0, deterministic=True, force_row_wise=True, verbose=-1,
        ).fit(self._table(cars), target)
        return self

    def _table(self, cars):
        table = cars[NUMBERS].copy()
        for name in CATEGORIES:
            table[name] = pd.Categorical(cars[name], categories=self.known[name])
        words = [f"trim_{re.sub(r'[^a-z0-9]', '_', word)}_{i}" for i, word in enumerate(self.words.get_feature_names_out())]
        return pd.concat([table, pd.DataFrame(self.words.transform(cars["trim"]).toarray(), index=cars.index, columns=words)], axis=1)

    def predict(self, cars):
        return self.trees.predict(self._table(cars))


def straight_line():
    """A linear model on the logarithm of the price: every brand, model and trim word moves the price by a percentage."""
    return make_pipeline(
        ColumnTransformer([
            ("numbers", make_pipeline(SimpleImputer(add_indicator=True), PolynomialFeatures(2), StandardScaler()), NUMBERS),
            ("categories", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=3), CATEGORIES),
            ("trim", CountVectorizer(token_pattern=WORDS, ngram_range=(1, 2), min_df=4, binary=True), "trim"),
        ]),
        Ridge(alpha=2),
    )


class Baseline:
    """What a person with a list would do: the usual price of this model at this age."""

    def fit(self, cars, target):
        table = pd.DataFrame({"model": cars["model"], "age": cars["age"], "price": target})
        self.exact = table.groupby(["model", "age"])["price"].median()
        self.model, self.age, self.all = table.groupby("model")["price"].median(), table.groupby("age")["price"].median(), float(np.median(target))
        return self

    def predict(self, cars):
        return np.array([self.exact.get((model, age), self.model.get(model, self.age.get(age, self.all))) for model, age in zip(cars["model"], cars["age"])])


class Pair:
    def fit(self, cars, target):
        self.parts = [Trees().fit(cars, target), straight_line().fit(cars, target)]
        return self

    def predict(self, cars):
        return np.mean([part.predict(cars) for part in self.parts], axis=0)


class Estimator:
    """Works on log prices, because an error of 50,000 means something else for a cheap car than for an expensive one.

    The range is conformal: the errors made on held-out cars of the same age group are sorted, and the range is as wide as the one that covers
    the share asked for. It needs no assumption about the shape of the errors.
    """

    def __init__(self, folds: int = 5, seed: int = 0):
        self.folds, self.seed = folds, seed

    def fit(self, cars: pd.DataFrame, price: np.ndarray):
        target, held_out = np.log(np.asarray(price, dtype=float)), np.zeros(len(cars))
        for learn, check in KFold(self.folds, shuffle=True, random_state=self.seed).split(cars):
            held_out[check] = Pair().fit(cars.iloc[learn], target[learn]).predict(cars.iloc[check])
        errors, groups = np.abs(target - held_out), np.digitize(cars["age"], AGES, right=True)
        self.errors = [np.sort(errors[groups == group]) for group in range(len(AGES) + 1)]
        self.pair = Pair().fit(cars, target)
        return self

    def predict(self, cars: pd.DataFrame, share: float = 0.9) -> pd.DataFrame:
        middle = self.pair.predict(cars)
        widths = []
        for errors in self.errors:
            rank = int(np.ceil((len(errors) + 1) * share))
            widths.append(errors[min(rank, len(errors)) - 1])
        width = np.array(widths)[np.digitize(cars["age"], AGES, right=True)]
        return pd.DataFrame({"price": np.exp(middle), "low": np.exp(middle - width), "high": np.exp(middle + width)}, index=cars.index)
