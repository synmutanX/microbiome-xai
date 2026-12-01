"""Verify a locale file against app/locales/en.yaml (used by the M12 translation pass).

Checks the invariants that tests/test_i18n.py also guards: identical key sets, identical
{placeholder} names per key, and no empty values. Exits non-zero on the first violation class,
printing every offending key.

Usage: python scripts/verify_locale.py <lang>   # e.g. ja, id
"""

from __future__ import annotations

import string
import sys
from pathlib import Path

import yaml

LOCALES = Path(__file__).resolve().parents[1] / "app" / "locales"


def load(lang: str) -> dict[str, str]:
    data = yaml.safe_load((LOCALES / f"{lang}.yaml").read_text(encoding="utf-8"))
    return {str(k): str(v) for k, v in (data or {}).items()}


def placeholders(text: str) -> set[str]:
    return {name for _, name, _, _ in string.Formatter().parse(text) if name is not None}


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    lang = sys.argv[1]
    en, other = load("en"), load(lang)
    missing = sorted(set(en) - set(other))
    extra = sorted(set(other) - set(en))
    empty = sorted(k for k, v in other.items() if not v.strip())
    bad_ph = sorted(k for k in set(en) & set(other)
                    if placeholders(en[k]) != placeholders(other[k]))
    for label, keys in (("missing keys", missing), ("extra keys", extra), ("empty values", empty),
                        ("placeholder mismatches", bad_ph)):
        if keys:
            print(f"[{lang}] {label}: {keys}")
    if missing or extra or empty or bad_ph:
        print(f"[{lang}] FAILED ({len(missing)} missing, {len(extra)} extra, {len(empty)} empty, "
              f"{len(bad_ph)} placeholder mismatches)")
        return 1
    print(f"[{lang}] OK: {len(other)} keys, identical key set and placeholders, no empty values")
    return 0


if __name__ == "__main__":
    sys.exit(main())
