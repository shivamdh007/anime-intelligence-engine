import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


DATA_PATH="data/anime_dataset.csv"

df = pd.read_csv(DATA_PATH)

df = df.fillna("")

# combine text features
df["combined_features"]=(
    df["genres"].astype(str)+" "+
    df["themes"].astype(str)+" "+
    df["synopsis"].astype(str)
)

vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=5000
)

feature_matrix = vectorizer.fit_transform(
    df["combined_features"]
)

similarity = cosine_similarity(
    feature_matrix
)


def recommend_anime(title, top_n=5):

    matches=df[
        df["title"].str.lower()==title.lower()
    ]

    if matches.empty:
        return {
            "error":"Anime not found"
        }

    idx=matches.index[0]

    scores=list(
        enumerate(
            similarity[idx]
        )
    )

    sorted_scores=sorted(
        scores,
        key=lambda x:x[1],
        reverse=True
    )[1:top_n+1]

    recommendations=[]

    for i,score in sorted_scores:

        recommendations.append({
            "title":df.iloc[i]["title"],
            "score":df.iloc[i]["score"],
            "genres":df.iloc[i]["genres"]
        })

    return recommendations