"""Dataset loader tests."""

from pathlib import Path

import pytest

from src.data.loader import load_sessions


def test_loader_reads_supplied_dataset() -> None:
    frame = load_sessions("dataset/ecommerce_sessions.csv")
    assert len(frame) == 12000
    assert "Converted" in frame.columns


def test_loader_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_sessions(tmp_path / "missing.csv")
