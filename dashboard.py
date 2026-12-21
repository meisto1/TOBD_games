"""Build a self-contained HTML dashboard from a completed Steam snapshot."""

import argparse
import json
from pathlib import Path

import pandas as pd

from prepare import ASPECTS, OUT, REPORTS, ROOT


MODELS = [
    "Ridge_baseline",
    "Ridge_extended",
    "RandomForest_baseline",
    "RandomForest_extended",
    "Dummy_median",
]
TEMPLATE = ROOT / "dashboard_template.html"


def read_report(name):
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def make_payload():
    fields = [
        "appid", "name", "genre_primary", "is_free", "price_usd", "age_days",
        "multiplayer", "os_set", "positive_ratio", "current_players",
        "xml_review_count", "review_sample_count", "eligible_model",
    ]
    games = pd.read_parquet(OUT / "analytics.parquet", columns=fields).set_index("appid")
    clusters = pd.read_parquet(OUT / "clusters.parquet", columns=["appid", "cluster"])
    split = pd.read_csv(REPORTS / "model_split.csv").set_index("appid")["split"]
    predictions = pd.read_csv(REPORTS / "test_predictions.csv", encoding="utf-8-sig")
    prep = read_report("preparation_report.json")
    local = read_report("hypothesis_result.json")
    context = read_report("environment.json")

    games = games.join(clusters.set_index("appid"), validate="one_to_one").join(split)
    test_ids = games.index[games["split"].eq("test")]
    assert games.index.is_unique and games["eligible_model"].sum() == prep["eligible_games"]
    assert set(split.index) == set(games.index[games["eligible_model"]])
    assert set(predictions["appid"]) == set(test_ids) and predictions["appid"].is_unique
    predicted_players = predictions.set_index("appid")["current_players"]
    assert predicted_players.eq(games["current_players"].reindex(predicted_players.index)).all()
    errors = predictions[MODELS].sub(predictions["log_players"], axis=0).abs()
    errors.index = predictions["appid"]
    family = local["selected_family_by_training_baseline_cv"]
    assert abs(errors[family + "_baseline"].mean() - local["baseline_test_MAE_log"]) < 1e-10
    assert abs(errors[family + "_extended"].mean() - local["extended_test_MAE_log"]) < 1e-10

    aspects = [f"aspect_{name}" for name in ASPECTS]
    reviews = pd.read_parquet(OUT / "reviews.parquet", columns=["appid", "voted_up", *aspects])
    assert set(reviews["appid"]).issubset(games.index)
    rates = reviews.groupby(["appid", "voted_up"])[aspects].agg(["size", "sum"])
    assert reviews.shape[0] == prep["reviews"]["clean_rows"]
    assert games["review_sample_count"].eq(reviews.groupby("appid").size().reindex(games.index, fill_value=0)).all()
    totals = {
        (appid, bool(vote)): [int(row[(aspects[0], "size")]), *[int(row[(a, "sum")]) for a in aspects]]
        for (appid, vote), row in rates.iterrows()
    }

    records = games.reset_index().rename(columns={
        "genre_primary": "genre", "is_free": "free", "price_usd": "price",
        "age_days": "age", "multiplayer": "multi", "os_set": "os",
        "positive_ratio": "rating", "current_players": "players",
        "xml_review_count": "rating_count", "review_sample_count": "review_count",
        "eligible_model": "eligible",
    }).to_json(orient="records", force_ascii=False, double_precision=12)
    rows = json.loads(records)
    no_reviews = [0] * (len(aspects) + 1)
    for row in rows:
        appid = row["appid"]
        row["votes"] = [totals.get((appid, vote), no_reviews) for vote in (False, True)]
        if appid in errors.index:
            row["errors"] = errors.loc[appid].tolist()

    archive_path = REPORTS / "archived_2_5.json"
    archive = read_report(archive_path.name) if archive_path.exists() else None
    if archive and archive["run_id"] != prep["run_id"]:
        archive = None
    current_summary = {
        "hypothesis": local,
        "models": pd.read_csv(REPORTS / "model_metrics.csv").to_dict(orient="records"),
    }
    return {
        "snapshot": prep["run_id"],
        "window": [prep["activity_time_min"], prep["activity_time_max"]],
        "games": rows,
        "main": {key: archive[key] for key in current_summary} if archive else current_summary,
        "archived": bool(archive),
        "local": local,
        "local_version": f"scikit-learn {context['sklearn']}, pandas {context['pandas']}",
        "model_keys": MODELS,
        "aspect_keys": list(ASPECTS),
    }


def build_dashboard(output=ROOT / "steam_dashboard.html"):
    data = make_payload()
    serialized = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    # Prevent any source title from closing the inline JSON element.
    serialized = serialized.replace("<", r"\u003c")
    html = TEMPLATE.read_text(encoding="utf-8").replace("__DASHBOARD_DATA__", serialized)
    output = Path(output)
    output.write_text(html, encoding="utf-8")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "steam_dashboard.html")
    args = parser.parse_args()
    print(build_dashboard(args.output))
