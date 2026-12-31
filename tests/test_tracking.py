"""Tests for the experiment records. They write to a temporary folder."""

import subprocess
from pathlib import Path

import pytest

from aerolex.evaluation import tracking
from aerolex.evaluation.tracking import Tracker, TrackingError, code_version, fingerprint

VERSION = {"git_commit": "abc", "uncommitted_changes": "false"}


@pytest.fixture(scope="module")
def shared(tmp_path_factory: pytest.TempPathFactory) -> Tracker:
    # Creating the database is slow, so all tests share one. The space is on purpose.
    return Tracker(tmp_path_factory.mktemp("with space") / "records.db")


@pytest.fixture
def tracker(shared: Tracker, monkeypatch: pytest.MonkeyPatch) -> Tracker:
    monkeypatch.setattr(tracking, "code_version", lambda: dict(VERSION))
    return shared


def save(tracker: Tracker, experiment: str = "search", **changes: object) -> str:
    values = {"params": {"k": 5}, "metrics": {"hit": 0.5}, "details": {"ranks": {"D01": 1}}}
    return tracker.record(experiment, "words", **(values | changes))


def test_everything_is_saved(tracker: Tracker) -> None:
    run = tracker.client.get_run(save(tracker))
    assert run.info.run_name == "words"
    assert run.info.status == "FINISHED"
    assert run.data.params == {"k": "5"}
    assert run.data.metrics == {"hit": 0.5}
    assert VERSION.items() <= run.data.tags.items()
    files = list((tracker.folder / "mlflow_files").rglob("details.json"))
    assert any(run.info.run_id in str(file) and "D01" in file.read_text() for file in files)


def test_runs_with_the_same_name_are_both_kept(tracker: Tracker) -> None:
    first, second = save(tracker, "twice"), save(tracker, "twice")
    assert first != second
    experiment = tracker.client.get_experiment_by_name("twice")
    assert len(tracker.client.search_runs([experiment.experiment_id])) == 2


def test_no_result_is_an_error(tracker: Tracker) -> None:
    with pytest.raises(TrackingError, match="nothing was measured"):
        save(tracker, metrics={})


@pytest.mark.parametrize("step", ["log_param", "log_metric"])
def test_a_value_that_was_not_saved_is_an_error(
    tracker: Tracker, monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    monkeypatch.setattr(tracker.client, step, lambda *args: None)
    with pytest.raises(TrackingError, match="differs"):
        save(tracker, f"lost {step}")
    experiment = tracker.client.get_experiment_by_name(f"lost {step}")
    [run] = tracker.client.search_runs([experiment.experiment_id])
    assert run.info.status == "FAILED"


def test_missing_details_file_is_an_error(
    tracker: Tracker, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tracker.client, "log_dict", lambda *args: None)
    with pytest.raises(TrackingError, match="differs"):
        save(tracker)


def test_mlflow_error_is_not_hidden(tracker: Tracker, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*args: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(tracker.client, "log_metric", broken)
    with pytest.raises(TrackingError, match="disk full"):
        save(tracker)


def test_fingerprint_ignores_line_ends_but_not_content(tmp_path: Path) -> None:
    windows, linux, other = (tmp_path / name for name in "abc")
    windows.write_bytes(b"one\r\ntwo\r\n")
    linux.write_bytes(b"one\ntwo\n")
    other.write_bytes(b"one\ntwo!\n")
    assert fingerprint(windows) == fingerprint(linux) != fingerprint(other)
    assert len(fingerprint(linux)) == 12


def test_code_version_shows_uncommitted_changes(tmp_path: Path) -> None:
    def git(*arguments: str) -> None:
        name = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
        subprocess.run(["git", *name, *arguments], cwd=tmp_path, check=True, capture_output=True)

    git("init")
    git("commit", "--allow-empty", "-m", "first")
    version = code_version(tmp_path)
    assert len(version["git_commit"]) == 40
    assert version["uncommitted_changes"] == "false"
    (tmp_path / "new.py").write_text("x")
    assert code_version(tmp_path)["uncommitted_changes"] == "true"


def test_no_git_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(TrackingError, match="git"):
        code_version(tmp_path / "missing")


def test_usage_data_is_not_sent() -> None:
    # MLflow is always silent inside pytest, so ask for our own setting instead.
    from mlflow.environment_variables import MLFLOW_DISABLE_TELEMETRY

    assert MLFLOW_DISABLE_TELEMETRY.get() is True
