"""Tests proving 158-pair registry completeness and 100% valid GS1 Mod-10 GTIN-14 identifiers."""
from __future__ import annotations

import json

from app.config import REGISTRY_PATH
from app.engine.gs1_util import compute_gtin14_check_digit, upgrade_gtin14, validate_gtin14


def test_gs1_official_reference_vector():
    assert compute_gtin14_check_digit("0001234560001") == "2"
    assert validate_gtin14("00012345600012") is True
    assert validate_gtin14("00012345600013") is False


def test_registry_has_158_complete_pairs():
    data = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    pairs = data["pairs"]
    assert len(pairs) == 158
    assert data["metadata"]["gs1_mod10_verified"] is True

    required = [
        "tall_man_a", "tall_man_b", "atc_a", "atc_b", "icd10_a", "icd10_b",
        "ncc_merp_level", "counseling_ar", "counseling_en", "gtin_a", "gtin_b",
        "routes_a", "routes_b", "strengths_a", "strengths_b",
    ]
    for p in pairs:
        for field in required:
            assert p.get(field), f"Pair {p['id']} missing {field}"
        assert isinstance(p["high_alert"], bool)


def test_all_316_gtins_pass_gs1_mod10_and_corruption_fails():
    data = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    pairs = data["pairs"]
    checked = 0
    for p in pairs:
        for key in ("gtin_a", "gtin_b"):
            gtin = p[key]
            assert validate_gtin14(gtin) is True, f"Invalid {key}={gtin} on pair {p['id']}"
            # Flip last check digit and confirm rejection
            wrong_digit = str((int(gtin[-1]) + 1) % 10)
            corrupted = gtin[:-1] + wrong_digit
            assert validate_gtin14(corrupted) is False
            checked += 1
    assert checked == 316
    assert upgrade_gtin14("06281000000013") == "06281000000010" or validate_gtin14(upgrade_gtin14("06281000000013"))
