"""Commit provenance without .git (training in a Docker container): $TINY_AERO_GIT_COMMIT fallback."""

from __future__ import annotations

import subprocess

from training import provenance as pv
from training import train


def _no_git(monkeypatch):
    def boom(*a, **k):
        raise OSError("no git")

    monkeypatch.setattr(subprocess, "run", boom)


def test_env_commit_is_used_only_without_git(monkeypatch):
    _no_git(monkeypatch)
    sha = "b9f7241" + "0" * 33
    monkeypatch.delenv(pv.ENV_COMMIT, raising=False)
    assert pv.git_commit() == "unknown" and train.git_sha() == "unknown"
    monkeypatch.setenv(pv.ENV_COMMIT, sha + "-dirty")
    assert pv.git_commit() == sha + "-dirty" and train.git_sha() == sha
    assert pv.provenance()["git_dirty"] is True


def test_env_commit_rejects_non_hash_values(monkeypatch):
    _no_git(monkeypatch)
    for bad in ("main", "HEAD", "abc", "b9f7241; rm -rf /", " "):
        monkeypatch.setenv(pv.ENV_COMMIT, bad)
        assert pv.git_commit() == "unknown", bad


def test_git_wins_over_env(monkeypatch):
    monkeypatch.setenv(pv.ENV_COMMIT, "f" * 40)
    c = pv.git_commit()
    if c != "unknown":  # running from a git checkout: the real commit is reported, not the env value
        assert not c.startswith("f" * 40)
