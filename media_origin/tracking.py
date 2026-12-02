"""Local-only experiment logging with MLflow."""

import os
import subprocess
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def experiment(name: str, params: dict):
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    import mlflow

    mlflow.set_tracking_uri(Path("logs/mlruns").resolve().as_uri())
    mlflow.set_experiment("media-origin")
    try:
        revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        revision = "uncommitted"
    with mlflow.start_run(run_name=name):
        mlflow.log_params({"git_revision": revision, **params})
        yield mlflow
