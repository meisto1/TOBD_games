"""Time the saved Steam snapshot locally, with a warm-up and paired join variants."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import platform
import tempfile
from time import perf_counter
from unittest.mock import patch

import pandas as pd
import pyarrow
import sklearn
from threadpoolctl import threadpool_limits

import analysis
from prepare import OUT, REPORTS, current_run, join_games, prepare_sources, write_prepared


def load_inputs(run):
    catalog = pd.read_parquet(OUT / "catalog.parquet")
    sample = pd.read_parquet(OUT / "sample.parquet")
    raw_files = [run / "run_config.json"]
    for kind in ("xml", "details", "players", "reviews"):
        raw_files.extend(path for path in (run / kind).iterdir() if path.suffix in {".xml", ".json"})
    return catalog, sample, {path: path.read_bytes() for path in raw_files}


def record(repeat, run, temporary_root):
    times, model_times = {}, []
    started = perf_counter()
    catalog, sample, raw = load_inputs(run)
    loaded_at = perf_counter()
    tables, quality, rejected = prepare_sources(run, raw)
    times["load"] = loaded_at - started
    times["prepare"] = perf_counter() - loaded_at

    orders = ("merge", "index") if repeat % 2 == 0 else ("index", "merge")
    joined, merge_times = {}, {}
    for method in orders:
        started = perf_counter()
        joined[method] = join_games(sample, tables, run.name, method)
        merge_times[method] = perf_counter() - started
    pd.testing.assert_frame_equal(joined["merge"], joined["index"], check_exact=True)

    tables["analytics"] = joined["merge"]
    out, reports = temporary_root / "data", temporary_root / "reports"
    started = perf_counter()
    summary = write_prepared(catalog, sample, tables, run.name, quality, rejected, out, reports)
    times["profile_and_store"] = perf_counter() - started

    with patch.multiple(analysis, OUT=out, REPORTS=reports, FIGURES=reports / "figures"):
        scores, hypothesis, _ = analysis.analyse(times, model_times)
    cv = pd.read_csv(reports / "cross_validation.csv")[["model","cv_MAE_log_mean"]]
    scores = scores.merge(cv.rename(columns={"cv_MAE_log_mean":"CV_MAE_log"}),
        on="model", how="left", validate="one_to_one")
    shared = sum(times[key] for key in ("load", "prepare", "profile_and_store", "analysis"))
    rows = [{"repeat":repeat, "stage":key, "method":"shared", "seconds":val} for key,val in times.items()]
    for method, seconds in merge_times.items():
        rows.append({"repeat":repeat, "stage":"merge", "method":method, "seconds":seconds})
        rows.append({"repeat":repeat, "stage":"total", "method":method, "seconds":shared+seconds})
    for row in model_times:
        row["repeat"] = repeat
    return rows, model_times, scores, hypothesis, summary, len(catalog)


def statistics(values, prefix=""):
    return {prefix + name + "_s": value for name,value in {
        "median":values.median(), "q1":values.quantile(.25), "q3":values.quantile(.75),
        "min":values.min(), "max":values.max(),
    }.items()}


def run_benchmark(repeats):
    source = current_run()
    stage_runs, model_runs = [], []
    pyarrow.set_cpu_count(1)
    pyarrow.set_io_thread_count(1)
    with threadpool_limits(limits=1):
        for repeat in range(repeats + 1):
            with tempfile.TemporaryDirectory(prefix="steam-benchmark-", dir=REPORTS) as root:
                stages, models, scores, hypothesis, prepared, catalog_count = record(repeat, source, Path(root))
            print("Прогрев" if repeat == 0 else f"Повтор {repeat}/{repeats}", flush=True)
            if repeat:
                stage_runs.extend(stages)
                model_runs.extend(models)

    stages_df = pd.DataFrame(stage_runs)
    stages_df.to_csv(REPORTS / "benchmark_runs.csv", index=False)
    stage_rows = [
        {"stage":stage, "method":method, "runs":len(group), **statistics(group["seconds"])}
        for (stage, method), group in stages_df.groupby(["stage", "method"], sort=False)
    ]
    pd.DataFrame(stage_rows).to_csv(REPORTS / "benchmark_stages.csv", index=False)

    models_df = pd.DataFrame(model_runs)
    models_df.to_csv(REPORTS / "benchmark_model_runs.csv", index=False)
    model_rows = []
    for model, group in models_df.groupby("model", sort=False):
        row = {"model":model}
        for key in ("cv", "fit", "predict", "fit_predict"):
            row.update(statistics(group[key + "_s"], key + "_"))
        model_rows.append(row)
    timing_models = pd.DataFrame(model_rows)
    result_models = scores.merge(timing_models, on="model", validate="one_to_one")
    result_models.to_csv(REPORTS / "benchmark_models.csv", index=False)
    config = json.loads((source / "run_config.json").read_text(encoding="utf-8"))
    collection = json.loads((source / "collection_report.json").read_text(encoding="utf-8"))
    start = datetime.strptime(source.name.removeprefix("steam_"), "%Y%m%dT%H%M%SZ")
    end = datetime.fromisoformat(collection["completed_at_utc"])
    response_types = {"xml":".xml", "details":".json", "players":".json", "reviews":".json"}
    response_counts = {
        kind:sum(1 for path in (source / kind).glob("*" + suffix) if not path.name.endswith(".meta.json"))
        for kind,suffix in response_types.items()
    }
    meta = {
        "snapshot_id":source.name, "repeats":repeats, "warmup":1, "threads":1,
        "hardware":{"processor":platform.processor() or platform.machine()},
        "os":platform.platform(),
        "versions":{"python":platform.python_version(), "pandas":pd.__version__,
            "sklearn":sklearn.__version__, "pyarrow":pyarrow.__version__},
        "volume":{"catalog_rows":catalog_count, "sample_games":prepared["sample_games"],
            "reviews":prepared["reviews"]["clean_rows"]},
        "hypothesis":hypothesis,
        "collection_history":{
            "run_elapsed_seconds":(end - start.replace(tzinfo=end.tzinfo)).total_seconds(),
            "response_files":response_counts,
            "workers":config.get("workers"),
        },
    }
    (REPORTS / "benchmark_metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least one")
    REPORTS.mkdir(exist_ok=True)
    run_benchmark(args.repeats)
