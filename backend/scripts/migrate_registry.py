"""Migrate the 158-pair LASA registry from safe-dose-v2 into safe-dose-v3
with true GS1 Mod-10 check digits on every GTIN-14 identifier.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app.engine.gs1_util import upgrade_gtin14, validate_gtin14  # noqa: E402

SOURCE_PATH = Path(r"C:\Users\PC\.gemini\antigravity\scratch\safe-dose-v2\backend\app\data\lasa_registry.json")
TARGET_PATH = BACKEND_DIR / "app" / "data" / "lasa_registry.json"

REQUIRED_FIELDS = [
    "id",
    "drug_a",
    "drug_b",
    "tall_man_a",
    "tall_man_b",
    "atc_a",
    "atc_b",
    "icd10_a",
    "icd10_b",
    "ncc_merp_level",
    "counseling_ar",
    "counseling_en",
    "gtin_a",
    "gtin_b",
    "routes_a",
    "routes_b",
    "strengths_a",
    "strengths_b",
]


def main() -> None:
    if not SOURCE_PATH.exists():
        raise FileNotFoundError(f"Source registry missing: {SOURCE_PATH}")

    data = json.loads(SOURCE_PATH.read_text(encoding="utf-8"))
    pairs = data["pairs"]
    upgraded_count = 0

    for pair in pairs:
        old_a = str(pair.get("gtin_a", ""))
        old_b = str(pair.get("gtin_b", ""))
        new_a = upgrade_gtin14(old_a)
        new_b = upgrade_gtin14(old_b)
        if new_a != old_a:
            upgraded_count += 1
        if new_b != old_b:
            upgraded_count += 1
        pair["gtin_a"] = new_a
        pair["gtin_b"] = new_b
        pair["high_alert"] = bool(pair.get("high_alert", False))

        # Verify completeness of every required field
        for field in REQUIRED_FIELDS:
            val = pair.get(field)
            if val is None or val == "" or val == []:
                raise ValueError(f"Pair id={pair.get('id')} missing required field {field!r}")

        assert validate_gtin14(pair["gtin_a"]), f"Invalid gtin_a on pair {pair['id']}"
        assert validate_gtin14(pair["gtin_b"]), f"Invalid gtin_b on pair {pair['id']}"

    meta = data.setdefault("metadata", {})
    meta["version"] = "3.0.0"
    meta["gs1_mod10_verified"] = True
    meta["gs1_gtins_verified"] = len(pairs) * 2
    meta["v3_registry_pairs_count"] = len(pairs)

    TARGET_PATH.parent.mkdir(parents=True, exist_ok=True)
    TARGET_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"MIGRATED_PAIRS={len(pairs)}")
    print(f"GTINS_TOTAL={len(pairs) * 2}")
    print(f"GTINS_MOD10_CORRECTED={upgraded_count}")
    print(f"ALL_GTINS_VALID={all(validate_gtin14(p['gtin_a']) and validate_gtin14(p['gtin_b']) for p in pairs)}")
    print(f"TARGET={TARGET_PATH}")


if __name__ == "__main__":
    main()
