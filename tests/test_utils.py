import csv
import json

import pytest
import yaml

from flappy_dda.utils import EpisodeLogger, make_run_dir


def test_run_dir_snapshots_config(tmp_path):
    cfg = {"seed": 3, "game": {"gravity": 0.25}}
    d = make_run_dir(tmp_path, "test", cfg, extra={"policy": "random"})
    assert yaml.safe_load((d / "config.yaml").read_text()) == cfg
    meta = json.loads((d / "meta.json").read_text())
    assert meta["policy"] == "random" and "git_commit" in meta
    assert make_run_dir(tmp_path, "test", cfg) != d  # never reuses a directory


def test_episode_logger_writes_rows_and_enforces_columns(tmp_path):
    path = tmp_path / "episodes.csv"
    with EpisodeLogger(path) as log:
        log.log({"episode": 0, "pipes_cleared": 2})
        log.log({"episode": 1, "pipes_cleared": 5})
        with pytest.raises(ValueError):
            log.log({"episode": 2})
    rows = list(csv.DictReader(open(path)))
    assert [r["pipes_cleared"] for r in rows] == ["2", "5"]
