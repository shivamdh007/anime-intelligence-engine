import joblib

from fastapi import FastAPI

from app.schemas import (
    AnimeInput,
    AnimeTitleRequest
)

from app.recommender import recommend_anime


app=FastAPI(
    title="Anime Intelligence Engine"
)


score_model=joblib.load(
    "models/anime_score_model.pkl"
)

hit_model=joblib.load(
    "models/anime_hit_model.pkl"
)


@app.get("/")
def home():
    return {
      "status":"running"
    }


@app.post("/predict-score")
def predict_score(anime:AnimeInput):

    data={
        "type":[anime.type],
        "source":[anime.source],
        "episodes":[anime.episodes],
        "year":[anime.year],
        "studios":[anime.studios],
        "genres":[anime.genres],
        "demographics":[anime.demographics],
        "members":[anime.members],
        "favorites":[anime.favorites]
    }

    import pandas as pd

    pred=score_model.predict(
        pd.DataFrame(data)
    )[0]

    return {
      "predicted_score":round(float(pred),2)
    }


@app.post("/predict-hit")
def predict_hit(anime:AnimeInput):

    import pandas as pd

    data={
        "type":[anime.type],
        "source":[anime.source],
        "episodes":[anime.episodes],
        "year":[anime.year],
        "studios":[anime.studios],
        "genres":[anime.genres],
        "demographics":[anime.demographics],
        "members":[anime.members],
        "favorites":[anime.favorites]
    }

    pred=hit_model.predict(
       pd.DataFrame(data)
    )[0]

    return {
      "likely_hit":bool(pred)
    }


@app.post("/recommend")
def recommend(req:AnimeTitleRequest):

    return {
       "recommendations":recommend_anime(
           req.title
       )
    }