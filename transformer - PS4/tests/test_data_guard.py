"""Tests for Phase 0 data-leak guard (P0-08 / REPO-T01)."""

from scripts.check_data_guard import check_files


def test_blocks_data_directory_and_secrets():
    errors = check_files(["data/raw/masked.csv", ".env", "models/model.joblib", "triagegrid.db"])
    assert len(errors) == 4


def test_allows_bom_and_code_files():
    errors = check_files(["hardware/bom.csv", "README.md", "scripts/check_data_guard.py"])
    assert errors == []
