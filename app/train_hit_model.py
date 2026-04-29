import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report


DATA_PATH="data/anime_dataset.csv"
MODEL_PATH="models/anime_hit_model.pkl"


def train_model():

    df = pd.read_csv(DATA_PATH)

    df = df.dropna(subset=["score"])

    # Create target
    df["hit"] = (
        df["score"] >= 8.0
    ).astype(int)

    for col in [
        "episodes",
        "year",
        "members",
        "favorites"
    ]:
        df[col]=pd.to_numeric(
            df[col],
            errors="coerce"
        )

    features = [
        "type",
        "source",
        "episodes",
        "year",
        "studios",
        "genres",
        "demographics",
        "members",
        "favorites"
    ]

    X=df[features]
    y=df["hit"]

    categorical=[
        "type",
        "source",
        "studios",
        "genres",
        "demographics"
    ]

    numeric=[
        "episodes",
        "year",
        "members",
        "favorites"
    ]

    preprocessor=ColumnTransformer([
        (
            "cat",
            Pipeline([
                (
                    "imputer",
                    SimpleImputer(
                        strategy="most_frequent"
                    )
                ),
                (
                    "encoder",
                    OneHotEncoder(
                        handle_unknown="ignore"
                    )
                )
            ]),
            categorical
        ),
        (
            "num",
            Pipeline([
                (
                    "imputer",
                    SimpleImputer(
                        strategy="median"
                    )
                )
            ]),
            numeric
        )
    ])

    model=Pipeline([
        (
            "prep",
            preprocessor
        ),
        (
            "rf",
            RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                class_weight="balanced"
            )
        )
    ])

    X_train,X_test,y_train,y_test=train_test_split(
        X,
        y,
        test_size=.2,
        random_state=42
    )

    print("Training hit model...")

    model.fit(
        X_train,
        y_train
    )

    preds=model.predict(X_test)

    print(
        classification_report(
            y_test,
            preds
        )
    )

    joblib.dump(
        model,
        MODEL_PATH
    )

    print("Hit model saved.")


if __name__=="__main__":
    train_model()