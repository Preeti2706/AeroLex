"""Keep a record of every experiment in MLflow.

WHAT: One MLflow run per method: what was tested, on which questions, and the scores.
WHY:  In v1 a published number did not match the logs. A number counts only if we can say
      which code, which questions and which settings produced it.
HOW:  MLflow writes to a database file on this computer; no server is needed to save.
      Each run stores the git commit, whether files had changes that were not committed,
      and a fingerprint of the question file. Everything is read back after saving, so a
      record that was not saved is an error and not a warning.
MATH: fingerprint = first 12 characters of SHA-256(file content)
DOCS: https://mlflow.org/docs/latest/ml/tracking/

See the records (CMD, from the project folder):
    set MLFLOW_DISABLE_TELEMETRY=true
    mlflow server --backend-store-uri sqlite:///data/mlflow.db --port 5000
"""

import hashlib
import logging
import os
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from aerolex.config import PROJECT_ROOT

logger = logging.getLogger(__name__)

# MLflow reads this when it is imported. Usage data must not leave this computer.
os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"


class TrackingError(RuntimeError):
    """Raised when an experiment could not be recorded completely."""


def fingerprint(path: Path) -> str:
    """Identify the content of a file. Windows and Linux line ends count as the same."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:12]


def code_version(root: Path = PROJECT_ROOT) -> dict[str, str]:
    """Return the git commit, and whether the files differ from it."""

    def git(*arguments: str) -> str:
        try:
            done = subprocess.run(
                ["git", *arguments], cwd=root, capture_output=True, text=True, check=True
            )
        except (OSError, subprocess.CalledProcessError) as error:
            raise TrackingError(f"Cannot read the code version from git: {error}") from error
        return done.stdout.strip()

    changed = bool(git("status", "--porcelain"))
    return {"git_commit": git("rev-parse", "HEAD"), "uncommitted_changes": str(changed).lower()}


class Tracker:
    """Writes runs to one MLflow database file."""

    def __init__(self, database: Path) -> None:
        from mlflow import MlflowClient  # slow to import, so only when it is used

        self.folder = database.resolve().parent
        self.folder.mkdir(parents=True, exist_ok=True)
        self.client = MlflowClient(tracking_uri=f"sqlite:///{database.resolve().as_posix()}")

    def _experiment(self, name: str) -> str:
        found = self.client.get_experiment_by_name(name)
        if found:
            return found.experiment_id
        files = (self.folder / "mlflow_files").as_uri()
        return self.client.create_experiment(name, artifact_location=files)

    def record(
        self,
        experiment: str,
        name: str,
        *,
        params: Mapping[str, object],
        metrics: Mapping[str, float],
        details: Mapping[str, Any],
    ) -> str:
        """Save one run, check that it was saved, and return its ID."""
        if not metrics:
            raise TrackingError(f"{name}: nothing was measured")
        tags = code_version()
        texts = {key: str(value) for key, value in params.items()}
        run_id = None
        try:
            run = self.client.create_run(self._experiment(experiment), run_name=name, tags=tags)
            run_id = run.info.run_id
            for key, text in texts.items():
                self.client.log_param(run_id, key, text)
            for key, value in metrics.items():
                self.client.log_metric(run_id, key, value)
            self.client.log_dict(run_id, dict(details), "details.json")
            saved = self.client.get_run(run_id).data
            same = (
                saved.params == texts
                and saved.metrics == dict(metrics)
                and tags.items() <= saved.tags.items()
                and [file.path for file in self.client.list_artifacts(run_id)] == ["details.json"]
            )
            if not same:
                raise TrackingError(f"{name}: the saved record differs from the result")
            self.client.set_terminated(run_id, "FINISHED")
        except Exception as error:
            if run_id:
                try:
                    self.client.set_terminated(run_id, "FAILED")
                except Exception:
                    logger.exception("Could not mark run %s as failed", run_id)
            if isinstance(error, TrackingError):
                raise
            raise TrackingError(f"{name}: could not be recorded: {error}") from error
        return run_id
