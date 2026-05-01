"""
MLB Game Outcome Predictor
AI Final Project - Machine Learning
"""

import os
import argparse
import warnings
import logging
from datetime import datetime, timedelta

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)

import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
import joblib

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    TF_AVAILABLE = True
    tf.get_logger().setLevel("ERROR")
except ImportError:
    TF_AVAILABLE = False


MLB_BASE = "https://statsapi.mlb.com/api/v1"
MODEL_PATH = "mlb_best_model.pkl"
SCALER_PATH = "mlb_scaler.pkl"
DATA_PATH = "mlb_training_data.csv"
RANDOM_STATE = 42


# ════════════════════════════════════════════════════════════════════════════
# DATA GENERATION
# ════════════════════════════════════════════════════════════════════════════

def generate_synthetic_data(n_games: int = 3000) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_STATE)

    home_win_pct = rng.beta(5, 5, n_games) * 0.45 + 0.275
    away_win_pct = rng.beta(5, 5, n_games) * 0.45 + 0.275

    home_era = rng.normal(4.10, 0.80, n_games).clip(1.5, 7.5)
    away_era = rng.normal(4.10, 0.80, n_games).clip(1.5, 7.5)

    home_ops = rng.normal(0.730, 0.045, n_games).clip(0.580, 0.900)
    away_ops = rng.normal(0.730, 0.045, n_games).clip(0.580, 0.900)

    home_last10 = rng.integers(0, 11, n_games)
    away_last10 = rng.integers(0, 11, n_games)

    home_run_diff = rng.normal(0, 0.6, n_games)
    away_run_diff = rng.normal(0, 0.6, n_games)

    home_days_rest = rng.choice([0, 1, 2, 3, 4], n_games, p=[0.10, 0.55, 0.20, 0.10, 0.05])
    away_days_rest = rng.choice([0, 1, 2, 3, 4], n_games, p=[0.10, 0.55, 0.20, 0.10, 0.05])

    division_rival = np.zeros(n_games)
    ballpark_factor = np.ones(n_games)

    logit = (
        0.50
        + 2.20 * (home_win_pct - away_win_pct)
        - 0.18 * (home_era - away_era)
        + 2.50 * (home_ops - away_ops)
        + 0.07 * (home_last10 - away_last10)
        + 0.30 * (home_run_diff - away_run_diff)
        + 0.05 * (home_days_rest - away_days_rest)
        + rng.normal(0, 0.60, n_games)
    )

    prob_home_win = 1 / (1 + np.exp(-logit))
    home_win = (rng.uniform(0, 1, n_games) < prob_home_win).astype(int)

    return pd.DataFrame({
        "home_win_pct": home_win_pct,
        "away_win_pct": away_win_pct,
        "win_pct_diff": home_win_pct - away_win_pct,
        "home_era": home_era,
        "away_era": away_era,
        "era_diff": away_era - home_era,
        "home_ops": home_ops,
        "away_ops": away_ops,
        "ops_diff": home_ops - away_ops,
        "home_last10_wins": home_last10,
        "away_last10_wins": away_last10,
        "last10_diff": home_last10 - away_last10,
        "home_run_diff": home_run_diff,
        "away_run_diff": away_run_diff,
        "run_diff_margin": home_run_diff - away_run_diff,
        "home_days_rest": home_days_rest,
        "away_days_rest": away_days_rest,
        "is_division_rival": division_rival,
        "ballpark_factor": ballpark_factor,
        "home_win": home_win,
    })


FEATURE_COLS = [
    "home_win_pct", "away_win_pct", "win_pct_diff",
    "home_era", "away_era", "era_diff",
    "home_ops", "away_ops", "ops_diff",
    "home_last10_wins", "away_last10_wins", "last10_diff",
    "home_run_diff", "away_run_diff", "run_diff_margin",
    "home_days_rest", "away_days_rest",
    "is_division_rival", "ballpark_factor",
]

TARGET_COL = "home_win"


def prepare_features(df):
    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COL].copy()
    X.fillna(X.median(), inplace=True)
    return X, y


# ════════════════════════════════════════════════════════════════════════════
# MODELS
# ════════════════════════════════════════════════════════════════════════════

def build_logistic_regression():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE, class_weight="balanced"))
    ])


def build_random_forest():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=10,
            random_state=RANDOM_STATE,
            class_weight="balanced",
            n_jobs=-1
        ))
    ])


def build_gradient_boosting():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            random_state=RANDOM_STATE
        ))
    ])


def build_neural_network(n_features):
    if not TF_AVAILABLE:
        return None

    model = keras.Sequential([
        layers.Input(shape=(n_features,)),
        layers.Dense(128, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.30),
        layers.Dense(64, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.20),
        layers.Dense(32, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model


# ════════════════════════════════════════════════════════════════════════════
# TRAINING
# ════════════════════════════════════════════════════════════════════════════

def evaluate_sklearn_model(name, pipeline, X_train, y_train, X_test, y_test):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    cv_scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1
    )

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    log.info(f"\n{'─' * 50}")
    log.info(f"Model: {name}")
    log.info(f"CV ROC-AUC: {cv_scores.mean():.4f}")
    log.info(f"Test Accuracy: {acc:.4f}")
    log.info(f"Test AUC: {auc:.4f}")
    log.info(f"\n{classification_report(y_test, y_pred, target_names=['Away Win', 'Home Win'])}")

    return {
        "name": name,
        "pipeline": pipeline,
        "cv_auc": cv_scores.mean(),
        "test_acc": acc,
        "test_auc": auc,
        "y_proba": y_proba
    }


def evaluate_neural_network(X_train_sc, y_train, X_test_sc, y_test):
    if not TF_AVAILABLE:
        return None

    model = build_neural_network(X_train_sc.shape[1])

    es = keras.callbacks.EarlyStopping(
        patience=10,
        restore_best_weights=True,
        monitor="val_loss"
    )

    model.fit(
        X_train_sc,
        y_train,
        validation_split=0.15,
        epochs=100,
        batch_size=64,
        callbacks=[es],
        verbose=0
    )

    y_proba = model.predict(X_test_sc, verbose=0).flatten()
    y_pred = (y_proba >= 0.5).astype(int)

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    log.info(f"\n{'─' * 50}")
    log.info("Model: Neural Network")
    log.info(f"Test Accuracy: {acc:.4f}")
    log.info(f"Test AUC: {auc:.4f}")
    log.info(f"\n{classification_report(y_test, y_pred, target_names=['Away Win', 'Home Win'])}")

    return {
        "name": "Neural Network",
        "model": model,
        "cv_auc": auc,
        "test_acc": acc,
        "test_auc": auc,
        "y_proba": y_proba
    }


def plot_roc_curves(results, y_test):
    plt.figure(figsize=(8, 6))

    for r in results:
        fpr, tpr, _ = roc_curve(y_test, r["y_proba"])
        plt.plot(fpr, tpr, label=f"{r['name']} AUC={r['test_auc']:.3f}")

    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("MLB Model ROC Curves")
    plt.legend()
    plt.tight_layout()
    plt.savefig("mlb_model_evaluation.png", dpi=150)
    plt.show()


def train_pipeline():
    log.info("=" * 60)
    log.info("MLB GAME OUTCOME PREDICTOR — TRAINING PIPELINE")
    log.info("=" * 60)

    df = generate_synthetic_data(3000)
    df.to_csv(DATA_PATH, index=False)

    X, y = prepare_features(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE
    )

    scaler = StandardScaler().fit(X_train)
    X_train_sc = scaler.transform(X_train)
    X_test_sc = scaler.transform(X_test)

    models = [
        ("Logistic Regression", build_logistic_regression()),
        ("Random Forest", build_random_forest()),
        ("Gradient Boosting", build_gradient_boosting()),
    ]

    results = []

    for name, model in models:
        results.append(evaluate_sklearn_model(name, model, X_train, y_train, X_test, y_test))

    nn_result = evaluate_neural_network(X_train_sc, y_train, X_test_sc, y_test)
    if nn_result:
        results.append(nn_result)

    best = max(results, key=lambda r: r["cv_auc"])

    log.info(f"\n{'═' * 50}")
    log.info(f"BEST MODEL: {best['name']}")
    log.info(f"CV AUC: {best['cv_auc']:.4f}")
    log.info(f"TEST AUC: {best['test_auc']:.4f}")
    log.info(f"TEST ACC: {best['test_acc']:.4f}")
    log.info(f"{'═' * 50}")

    if "pipeline" in best:
        joblib.dump(best["pipeline"], MODEL_PATH)
        joblib.dump(scaler, SCALER_PATH)
        log.info(f"Saved model → {MODEL_PATH}")
        log.info(f"Saved scaler → {SCALER_PATH}")
    else:
        best["model"].save("mlb_nn_model.keras")
        joblib.dump(scaler, SCALER_PATH)

    plot_roc_curves(results, y_test)

    return best


# ════════════════════════════════════════════════════════════════════════════
# PREDICTION
# ════════════════════════════════════════════════════════════════════════════

def predict_game(
    pipeline,
    scaler,
    home_win_pct,
    away_win_pct,
    home_era,
    away_era,
    home_ops,
    away_ops,
    home_last10,
    away_last10,
    home_run_diff,
    away_run_diff,
    home_days_rest,
    away_days_rest,
    division_rival=0,
    ballpark_factor=1.00,
    home_team="Home Team",
    away_team="Away Team"
):
    sample = pd.DataFrame([{
        "home_win_pct": home_win_pct,
        "away_win_pct": away_win_pct,
        "win_pct_diff": home_win_pct - away_win_pct,
        "home_era": home_era,
        "away_era": away_era,
        "era_diff": away_era - home_era,
        "home_ops": home_ops,
        "away_ops": away_ops,
        "ops_diff": home_ops - away_ops,
        "home_last10_wins": home_last10,
        "away_last10_wins": away_last10,
        "last10_diff": home_last10 - away_last10,
        "home_run_diff": home_run_diff,
        "away_run_diff": away_run_diff,
        "run_diff_margin": home_run_diff - away_run_diff,
        "home_days_rest": home_days_rest,
        "away_days_rest": away_days_rest,
        "is_division_rival": division_rival,
        "ballpark_factor": ballpark_factor,
    }])

    X_sample = sample[FEATURE_COLS]

    if hasattr(pipeline, "predict_proba"):
        prob_home = pipeline.predict_proba(X_sample)[0][1]
    else:
        X_sc = scaler.transform(X_sample)
        prob_home = float(pipeline.predict(X_sc, verbose=0)[0][0])

    prob_away = 1 - prob_home
    winner = home_team if prob_home >= 0.5 else away_team

    return {
        "home_team": home_team,
        "away_team": away_team,
        "prob_home": prob_home,
        "prob_away": prob_away,
        "prediction": winner,
        "confidence": max(prob_home, prob_away)
    }


def predict_pipeline():
    if not os.path.exists(MODEL_PATH):
        log.error("No saved model found. Run: py MLBProjectAI.py --mode train")
        return

    pipeline = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH) if os.path.exists(SCALER_PATH) else None

    result = predict_game(
        pipeline,
        scaler,
        home_win_pct=0.565,
        away_win_pct=0.523,
        home_era=3.62,
        away_era=4.11,
        home_ops=0.762,
        away_ops=0.731,
        home_last10=7,
        away_last10=5,
        home_run_diff=0.55,
        away_run_diff=0.10,
        home_days_rest=1,
        away_days_rest=2,
        home_team="New York Yankees",
        away_team="Boston Red Sox"
    )

    print("\nMLB GAME PREDICTION")
    print(f"{result['away_team']} @ {result['home_team']}")
    print(f"{result['home_team']}: {result['prob_home'] * 100:.1f}%")
    print(f"{result['away_team']}: {result['prob_away'] * 100:.1f}%")
    print(f"Prediction: {result['prediction']} wins")


# ════════════════════════════════════════════════════════════════════════════
# LIVE MLB API FEATURES
# ════════════════════════════════════════════════════════════════════════════

def fetch_team_auto_stats(team_id: int) -> dict:
    season = datetime.today().year
    stats_url = f"{MLB_BASE}/teams/{team_id}/stats"

    def get_stat(group):
        try:
            params = {
                "stats": "season",
                "group": group,
                "season": season,
                "sportId": 1
            }

            r = requests.get(stats_url, params=params, timeout=10)
            r.raise_for_status()

            stats = r.json().get("stats", [])
            if not stats:
                return {}

            splits = stats[0].get("splits", [])
            if not splits:
                return {}

            return splits[0].get("stat", {})

        except Exception:
            return {}

    hitting = get_stat("hitting")
    pitching = get_stat("pitching")

    runs_scored = float(hitting.get("runs", 700))
    runs_allowed = float(pitching.get("runs", 700))
    games_played = float(hitting.get("gamesPlayed", 162))

    run_diff_per_game = (
        (runs_scored - runs_allowed) / games_played
        if games_played > 0 else 0.0
    )

    return {
        "ops": float(hitting.get("ops", 0.730)),
        "era": float(pitching.get("era", 4.10)),
        "run_diff": run_diff_per_game
    }


def fetch_last10_and_rest(team_id: int) -> dict:
    today = datetime.today()
    start = (today - timedelta(days=30)).strftime("%Y-%m-%d")
    end = today.strftime("%Y-%m-%d")

    url = f"{MLB_BASE}/schedule"

    params = {
        "sportId": 1,
        "startDate": start,
        "endDate": end,
        "teamId": team_id,
        "gameType": "R"
    }

    try:
        r = requests.get(url, params=params, timeout=10)
        r.raise_for_status()
        data = r.json()
    except Exception:
        return {"last10": 5, "rest": 1}

    completed_games = []

    for date_block in data.get("dates", []):
        for game in date_block.get("games", []):
            home = game["teams"]["home"]
            away = game["teams"]["away"]

            if "isWinner" in home and "isWinner" in away:
                completed_games.append(game)

    completed_games = sorted(
        completed_games,
        key=lambda x: x["gameDate"],
        reverse=True
    )

    last10_games = completed_games[:10]

    wins = 0

    for game in last10_games:
        home = game["teams"]["home"]
        away = game["teams"]["away"]

        if home["team"]["id"] == team_id and home.get("isWinner"):
            wins += 1
        elif away["team"]["id"] == team_id and away.get("isWinner"):
            wins += 1

    if completed_games:
        last_game_date = datetime.strptime(
            completed_games[0]["gameDate"],
            "%Y-%m-%dT%H:%M:%SZ"
        )

        rest_days = (today - last_game_date).days
        rest_days = max(0, min(rest_days, 4))
    else:
        rest_days = 1

    return {
        "last10": wins if last10_games else 5,
        "rest": rest_days
    }


def fetch_todays_games_with_stats():
    today = datetime.today().strftime("%Y-%m-%d")

    url = f"{MLB_BASE}/schedule"

    params = {
        "sportId": 1,
        "date": today,
        "hydrate": "team,probablePitcher"
    }

    try:
        r = requests.get(url, params=params, timeout=10)
        r.raise_for_status()
        data = r.json()
    except Exception:
        return []

    def win_pct(record):
        wins = record.get("wins", 0)
        losses = record.get("losses", 0)
        return wins / (wins + losses) if wins + losses > 0 else 0.500

    games = []

    for date_block in data.get("dates", []):
        for game in date_block.get("games", []):
            home = game["teams"]["home"]
            away = game["teams"]["away"]

            home_team = home["team"]
            away_team = away["team"]

            home_id = home_team["id"]
            away_id = away_team["id"]

            home_stats = fetch_team_auto_stats(home_id)
            away_stats = fetch_team_auto_stats(away_id)

            home_recent = fetch_last10_and_rest(home_id)
            away_recent = fetch_last10_and_rest(away_id)

            games.append({
                "matchup": f'{away_team["name"]} @ {home_team["name"]}',
                "home_team": home_team["name"],
                "away_team": away_team["name"],

                "home_win_pct": win_pct(home.get("leagueRecord", {})),
                "away_win_pct": win_pct(away.get("leagueRecord", {})),

                "home_ops": home_stats["ops"],
                "away_ops": away_stats["ops"],

                "home_era": home_stats["era"],
                "away_era": away_stats["era"],

                "home_last10": home_recent["last10"],
                "away_last10": away_recent["last10"],

                "home_run_diff": home_stats["run_diff"],
                "away_run_diff": away_stats["run_diff"],

                "home_rest": home_recent["rest"],
                "away_rest": away_recent["rest"],

                "division_rival": 0,
                "ballpark_factor": 1.00
            })

    return games


# ════════════════════════════════════════════════════════════════════════════
# STREAMLIT DASHBOARD
# ════════════════════════════════════════════════════════════════════════════

def run_dashboard():
    try:
        import streamlit as st
    except ImportError:
        log.error("Streamlit not installed. Run: py -m pip install streamlit")
        return

    st.set_page_config(page_title="MLB Predictor", page_icon="⚾", layout="wide")

    st.title("⚾ MLB Game Outcome Predictor")
    st.markdown("*AI Final Project — Machine Learning | Fully Automated Daily MLB Predictions*")

    if not os.path.exists(MODEL_PATH):
        with st.spinner("Training model on synthetic data..."):
            train_pipeline()

    pipeline = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH) if os.path.exists(SCALER_PATH) else None

    st.subheader("Today's MLB Matchup Predictions")

    with st.spinner("Loading today's MLB schedule and live team statistics..."):
        games = fetch_todays_games_with_stats()

    if not games:
        st.warning("No MLB games found today or the MLB API is unavailable.")
        return

    prediction_rows = []

    for game in games:
        result = predict_game(
            pipeline,
            scaler,
            home_win_pct=game["home_win_pct"],
            away_win_pct=game["away_win_pct"],
            home_era=game["home_era"],
            away_era=game["away_era"],
            home_ops=game["home_ops"],
            away_ops=game["away_ops"],
            home_last10=game["home_last10"],
            away_last10=game["away_last10"],
            home_run_diff=game["home_run_diff"],
            away_run_diff=game["away_run_diff"],
            home_days_rest=game["home_rest"],
            away_days_rest=game["away_rest"],
            division_rival=0,
            ballpark_factor=1.00,
            home_team=game["home_team"],
            away_team=game["away_team"]
        )

        prediction_rows.append({
            "Matchup": game["matchup"],
            "Predicted Winner": result["prediction"],
            "Confidence": f"{result['confidence'] * 100:.1f}%",
            "Home Win Probability": f"{result['prob_home'] * 100:.1f}%",
            "Away Win Probability": f"{result['prob_away'] * 100:.1f}%",
            "Home Win %": round(game["home_win_pct"], 3),
            "Away Win %": round(game["away_win_pct"], 3),
            "Home OPS": round(game["home_ops"], 3),
            "Away OPS": round(game["away_ops"], 3),
            "Home ERA": round(game["home_era"], 2),
            "Away ERA": round(game["away_era"], 2),
            "Home Last 10 Wins": game["home_last10"],
            "Away Last 10 Wins": game["away_last10"],
            "Home Run Diff/G": round(game["home_run_diff"], 2),
            "Away Run Diff/G": round(game["away_run_diff"], 2),
            "Home Rest Days": game["home_rest"],
            "Away Rest Days": game["away_rest"],
        })

    predictions_df = pd.DataFrame(prediction_rows)

    st.dataframe(predictions_df, use_container_width=True)

    st.markdown("---")
    st.caption(
        "This dashboard automatically loads today's MLB schedule, team win percentage, OPS, ERA, "
        "last-10 record, run differential per game, and rest days from MLB Stats API data. "
        "Division rivalry and ballpark factor are held constant for this prototype."
    )


# ════════════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import sys

    if "streamlit" in sys.modules:
        run_dashboard()
    else:
        parser = argparse.ArgumentParser(description="MLB Game Outcome Predictor")
        parser.add_argument(
            "--mode",
            choices=["train", "predict"],
            default="train"
        )

        args = parser.parse_args()

        if args.mode == "train":
            train_pipeline()

        elif args.mode == "predict":
            predict_pipeline()