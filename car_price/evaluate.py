"""python -m car_price.evaluate   Writes reports/metrics.json and the figure."""
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, train_test_split

from .data import DATA, features, load
from .model import AGES, Baseline, Estimator, Pair, Trees, straight_line

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPORTS = Path(__file__).resolve().parent.parent / "reports"
ROUNDS = 3


def scores(price, guess):
    off = np.abs(price - guess) / price
    return {"r2": r2_score(price, guess), "mae": mean_absolute_error(price, guess), "median_error": 100 * np.median(off), "within_20": 100 * np.mean(off < 0.2)}


def crossed(cars, price, make):
    """Every car is priced once in each round by a model that never saw it. Returns the scores of each round."""
    rounds = []
    for seed in range(ROUNDS):
        guess = np.zeros(len(cars))
        for learn, check in KFold(5, shuffle=True, random_state=seed).split(cars):
            guess[check] = np.exp(make().fit(cars.iloc[learn], np.log(price[learn])).predict(cars.iloc[check]))
        rounds.append(scores(price, guess))
    return {name: {"mean": round(float(np.mean([r[name] for r in rounds])), 3), "spread": round(float(np.ptp([r[name] for r in rounds])), 3)} for name in rounds[0]}


def coverage(cars, price):
    """How often the real price falls inside a range that promises 90%, on fifths of the data kept completely aside."""
    inside, group, widths = [], [], []
    for learn, check in KFold(5, shuffle=True, random_state=1).split(cars):
        answer = Estimator().fit(cars.iloc[learn], price[learn]).predict(cars.iloc[check])
        inside.append((price[check] >= answer["low"]) & (price[check] <= answer["high"]))
        widths.append(answer["high"] / answer["price"] - 1)
        group.append(np.digitize(cars["age"].iloc[check], AGES, right=True))
    inside, group, widths = np.concatenate(inside), np.concatenate(group), np.concatenate(widths)
    names = ["up to 5 years", "6 to 10 years", "older"]
    return {"promised": 90, "all": round(100 * inside.mean(), 1), **{name: {"covered": round(100 * inside[group == i].mean(), 1), "range": f"+{100 * np.median(widths[group == i]):.0f}%", "cars": int((group == i).sum())} for i, name in enumerate(names)}}


def repeated_rows():
    """The same model on one random split of the file as it comes, with its repeated rows, against the cleaned file."""
    raw = pd.read_csv(DATA)
    result = {}
    for name, table in (("with repeated rows", raw), ("without", raw.drop_duplicates())):
        rounds = []
        for seed in range(5):
            learn, check = train_test_split(table, test_size=0.2, random_state=seed)
            model = Pair().fit(features(learn), np.log(learn["selling_price"].to_numpy(float)))
            rounds.append(scores(check["selling_price"].to_numpy(float), np.exp(model.predict(features(check)))))
        result[name] = {"r2": round(float(np.mean([r["r2"] for r in rounds])), 3), "median_error": round(float(np.mean([r["median_error"] for r in rounds])), 1)}
    return result


def figure(cars, price):
    learn, check = train_test_split(np.arange(len(cars)), test_size=0.2, random_state=3)
    answer = Estimator().fit(cars.iloc[learn], price[learn]).predict(cars.iloc[check])
    inside = (price[check] >= answer["low"]) & (price[check] <= answer["high"])
    fig, axis = plt.subplots(figsize=(8, 5.2), dpi=150)
    axis.plot([2e4, 9e6], [2e4, 9e6], color="#8b97a8", lw=1.2, zorder=1)
    axis.scatter(answer["price"][inside], price[check][inside], s=16, color="#1579e6", alpha=0.55, lw=0, label="inside its 90% range")
    axis.scatter(answer["price"][~inside], price[check][~inside], s=22, color="#d9480f", lw=0, label="outside it")
    axis.set(xscale="log", yscale="log", xlabel="Estimated price (rupees)", ylabel="Selling price (rupees)", xlim=(3e4, 6e6), ylim=(2e4, 9e6))
    axis.set_title(f"{len(check)} cars the model had not seen", loc="left", fontweight="bold")
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(alpha=0.18)
    axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(REPORTS / "estimates.png")


def main():
    REPORTS.mkdir(exist_ok=True)
    listings = load()
    cars, price = features(listings), listings["selling_price"].to_numpy(float)
    result = {
        "cars": len(cars), "rows_in_file": len(pd.read_csv(DATA)),
        "models": {"usual price of the model at its age": crossed(cars, price, Baseline), "linear": crossed(cars, price, straight_line), "trees": crossed(cars, price, Trees), "average of both": crossed(cars, price, Pair)},
        "range": coverage(cars, price), "repeated_rows": repeated_rows(),
    }
    figure(cars, price)
    (REPORTS / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
