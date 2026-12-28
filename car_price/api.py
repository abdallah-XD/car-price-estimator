"""uvicorn car_price.api:app, then open http://127.0.0.1:8000"""
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .data import FUELS, GEARS, LAST_YEAR, OWNERS, SELLERS, features, load
from .model import Estimator


class Car(BaseModel):
    name: str = Field(min_length=2, max_length=80, examples=["Maruti Swift Dzire VDI"])
    year: int = Field(ge=1992, le=LAST_YEAR)
    km_driven: int = Field(ge=1, le=1_000_000)
    fuel: Literal[tuple(FUELS)]
    seller_type: Literal[tuple(SELLERS)] = "Individual"
    transmission: Literal[tuple(GEARS)] = "Manual"
    owner: Literal[tuple(OWNERS)] = "First Owner"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Learning takes a few seconds, so there is no saved model file to trust or to keep in step with the code.
    listings = load()
    app.state.listings, app.state.features = listings, features(listings)
    app.state.estimator = Estimator().fit(app.state.features, listings["selling_price"].to_numpy(float))
    yield


app = FastAPI(title="Used car prices", description="An estimate with the range that held nine real prices out of ten.", lifespan=lifespan)


@app.get("/", include_in_schema=False)
def page():
    return FileResponse(Path(__file__).with_name("page.html"))


@app.get("/choices")
def choices(request: Request):
    """What the form offers: every name in the listings under its brand."""
    names = {}
    for brand, name in sorted(set(zip(request.app.state.features["brand"], request.app.state.listings["name"]))):
        names.setdefault(brand, []).append(name)
    return {"names": names, "years": [1992, LAST_YEAR], "fuel": FUELS, "seller_type": SELLERS, "transmission": GEARS, "owner": list(OWNERS)}


@app.post("/estimate")
def estimate(car: Car, request: Request):
    state = request.app.state
    asked = features(pd.DataFrame([car.model_dump()])).iloc[[0]]
    model, brand = asked["model"].iloc[0], asked["brand"].iloc[0]
    if brand not in set(state.features["brand"]):
        raise HTTPException(422, f"There is no {brand} among the {len(state.listings):,} listings, so an estimate would be a guess.")
    answer = state.estimator.predict(asked).iloc[0]
    same = state.features["model"] == model
    near = state.listings[same].assign(gap=(state.listings["year"] - car.year).abs() + (state.listings["km_driven"] - car.km_driven).abs() / 20_000 + (state.listings["name"] != car.name))
    return {
        **{key: round(float(answer[key]), -3) for key in ("price", "low", "high")}, "currency": "INR", "same_model": int(same.sum()),
        "like_it": near.nsmallest(4, "gap")[["name", "year", "km_driven", "selling_price"]].to_dict("records"),
    }
