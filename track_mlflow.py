"""Optional MLflow logging for autoresearch. Not imported by train.py.

Run after an experiment is recorded in results.tsv:
    uv run --with mlflow track_mlflow.py

Logs the last results.tsv row (commit, status, description) plus the metrics
from run.log's summary block as one MLflow run. The experiment is named after
the git branch, so each autoresearch/<tag> session groups together.
Set MLFLOW_TRACKING_URI to use a server; default is a local mlflow.db (view with `uv run --with mlflow mlflow ui`).
"""
import csv
import re
import subprocess
import sys

import mlflow


def parse_summary(path):
    # shortcut: assumes the "---" summary block format of train.py, not a general log parser
    return {k: float(v) for k, v in re.findall(r"^(\w+):\s+(-?[\d.]+)$", open(path).read(), re.M)}


def main(log="run.log", tsv="results.tsv"):
    rows = list(csv.DictReader(open(tsv), delimiter="\t"))
    if not rows:
        sys.exit(f"{tsv} has no rows to log")
    row = rows[-1]
    branch = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True, text=True).stdout.strip()
    mlflow.set_experiment(branch or "autoresearch")
    with mlflow.start_run(run_name=f"{row['commit']} {row['description']}"[:100]):
        mlflow.set_tags({k: row[k] for k in ("commit", "status", "description")})
        mlflow.log_metrics(parse_summary(log))  # empty for crashes: no summary block
        mlflow.log_artifact("train.py")  # the full config of this experiment


if __name__ == "__main__":
    main(*sys.argv[1:])
