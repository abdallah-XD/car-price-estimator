"""Loads the listings and turns a name such as 'Maruti Swift Dzire VDI 1.3' into things a model can use."""
import re
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data" / "car-dekho.csv"
LAST_YEAR = 2020
OWNERS = {"Test Drive Car": 0, "First Owner": 1, "Second Owner": 2, "Third Owner": 3, "Fourth & Above Owner": 4}
FUELS = ["Petrol", "Diesel", "CNG", "LPG", "Electric"]
SELLERS = ["Individual", "Dealer", "Trustmark Dealer"]
GEARS = ["Manual", "Automatic"]
TWO_WORD_BRANDS = {"Land": "Land Rover"}
CATEGORIES = ["brand", "model", "fuel", "seller", "gears"]
NUMBERS = ["age", "log_km", "km_a_year", "owner", "litres"]


def load(path=DATA) -> pd.DataFrame:
    """One row for each different listing. The file repeats 763 rows; left in, the same car would sit on both sides of a test."""
    raw = pd.read_csv(path)
    return raw.drop_duplicates(ignore_index=True)


def split_name(name: str) -> tuple[str, str, float, str]:
    """Brand, model, engine size in litres when it is written, and the rest, which names the trim."""
    words = name.split()
    brand = TWO_WORD_BRANDS.get(words[0], words[0])
    rest = words[len(brand.split()):]
    model = f"{brand} {rest[0]}" if rest else brand
    trim = " ".join(rest[1:])
    size = re.search(r"\b([0-7]\.\d)\b", trim)
    return brand, model, float(size.group(1)) if size else np.nan, trim.lower()


def features(cars: pd.DataFrame) -> pd.DataFrame:
    names = pd.DataFrame([split_name(name) for name in cars["name"]], columns=["brand", "model", "litres", "trim"], index=cars.index)
    age = LAST_YEAR + 1 - cars["year"]
    return names.assign(
        fuel=cars["fuel"], seller=cars["seller_type"], gears=cars["transmission"], owner=cars["owner"].map(OWNERS).astype(float),
        age=age.astype(float), log_km=np.log1p(cars["km_driven"]), km_a_year=cars["km_driven"] / age,
    )
