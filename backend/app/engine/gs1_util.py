"""GS1 GTIN-14 Mod-10 check-digit utilities (SFDA RSD compliant)."""
from __future__ import annotations


def compute_gtin14_check_digit(prefix13: str) -> str:
    """Compute the GS1 Mod-10 check digit for a 13-digit GTIN-14 data prefix.

    From right to left starting at position 13 (0-based index 12), weights alternate
    3, 1, 3, 1, ... Equivalently, for 0-based index i in 0..12: even i -> 3, odd i -> 1.
    """
    digits = prefix13.strip()
    if len(digits) != 13 or not digits.isdigit():
        raise ValueError(f"Expected exactly 13 ASCII digits for GTIN-14 prefix, got {prefix13!r}")
    total = sum(int(ch) * (3 if i % 2 == 0 else 1) for i, ch in enumerate(digits))
    return str((10 - (total % 10)) % 10)


def upgrade_gtin14(gtin: str) -> str:
    """Normalize a GTIN string to 14 digits with a valid GS1 Mod-10 check digit."""
    cleaned = "".join(ch for ch in str(gtin).strip() if ch.isdigit())
    if not cleaned:
        raise ValueError("Cannot upgrade empty GTIN value")
    if len(cleaned) >= 14:
        prefix13 = cleaned[:13]
    else:
        prefix13 = cleaned.zfill(13)
    return prefix13 + compute_gtin14_check_digit(prefix13)


def validate_gtin14(gtin: str) -> bool:
    """Return True iff gtin is 14 ASCII digits with a valid GS1 Mod-10 check digit."""
    if not isinstance(gtin, str):
        return False
    s = gtin.strip()
    if len(s) != 14 or not s.isdigit():
        return False
    return s[13] == compute_gtin14_check_digit(s[:13])
