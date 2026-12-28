import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from car_price.api import app
from car_price.data import features, load, split_name
from car_price.model import Estimator

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as open_client:
        yield open_client


def car(**changes):
    return {"name": "Maruti Swift Dzire VDI", "year": 2015, "km_driven": 60000, "fuel": "Diesel", **changes}


def test_repeated_rows_are_dropped():
    listings = load()
    assert len(listings) == 3577 and not listings.duplicated().any()


@pytest.mark.parametrize("name, expected", [
    ("Maruti Swift Dzire VDI", ("Maruti", "Maruti Swift", None, "dzire vdi")),
    ("Hyundai Verna 1.6 SX", ("Hyundai", "Hyundai Verna", 1.6, "1.6 sx")),
    ("Land Rover Discovery Sport", ("Land Rover", "Land Rover Discovery", None, "sport")),
    ("Jeep", ("Jeep", "Jeep", None, "")),
])
def test_names_are_split(name, expected):
    brand, model, litres, trim = split_name(name)
    assert (brand, model, None if np.isnan(litres) else litres, trim) == expected


def test_the_price_is_never_a_feature():
    listings = load().head(50)
    pd.testing.assert_frame_equal(features(listings), features(listings.assign(selling_price=1)))


def test_the_range_keeps_its_promise_on_cars_it_never_saw():
    listings = load().sample(frac=1, random_state=4)
    cars, price = features(listings), listings["selling_price"].to_numpy(float)
    answer = Estimator().fit(cars.iloc[:2800], price[:2800]).predict(cars.iloc[2800:])
    inside = ((price[2800:] >= answer["low"]) & (price[2800:] <= answer["high"])).mean()
    assert 0.86 < inside < 0.95
    assert np.median(np.abs(answer["price"] - price[2800:]) / price[2800:]) < 0.16


def test_an_estimate_is_sensible(client):
    answer = client.post("/estimate", json=car()).json()
    assert answer["low"] < answer["price"] < answer["high"]
    assert 350_000 < answer["price"] < 600_000 and len(answer["like_it"]) == 4
    assert all(item["name"].startswith("Maruti Swift") for item in answer["like_it"])


def test_older_cars_cost_less(client):
    prices = [client.post("/estimate", json=car(year=year)).json()["price"] for year in (2008, 2012, 2016, 2019)]
    assert prices == sorted(prices)


@pytest.mark.parametrize("changes", [{"year": 2030}, {"km_driven": 0}, {"fuel": "Water"}, {"name": ""}, {"name": "Lada Niva"}])
def test_what_it_cannot_price_is_refused(client, changes):
    assert client.post("/estimate", json=car(**changes)).status_code == 422


def test_every_name_offered_can_be_priced(client):
    choices = client.get("/choices").json()
    for brand, names in choices["names"].items():
        assert client.post("/estimate", json=car(name=names[0])).status_code == 200, brand


def test_the_readme_quotes_the_measured_numbers():
    measured, text = json.loads((ROOT / "reports" / "metrics.json").read_text(encoding="utf-8")), (ROOT / "README.md").read_text(encoding="utf-8")
    best, repeats = measured["models"]["average of both"], measured["repeated_rows"]
    for number in (f"{best['r2']['mean']:.2f}", f"{best['median_error']['mean']:.1f}%", f"{measured['range']['all']}%", f"{repeats['with repeated rows']['r2']:.2f}", f"{repeats['without']['r2']:.2f}"):
        assert number in text
