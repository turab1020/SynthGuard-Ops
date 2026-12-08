"""Find columns that probably hold personal data. Findings never contain the matching values."""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

MIN_MATCH_SHARE = 0.2  # share of non-empty values that must match before a column is reported
NAME_CONFIDENCE = 0.6  # confidence for a finding based on the column name alone
SCREEN_SAMPLE = 200  # values checked first; the full column is scanned only if some match

VALUE_PATTERNS: dict[str, re.Pattern[str]] = {
    "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "url": re.compile(r"(https?://|www\.)\S+", re.IGNORECASE),
    "ip_address": re.compile(r"(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)"),
    # Pakistani CNIC 12345-1234567-1 and US SSN 123-45-6789 (both with dashes).
    "national_id": re.compile(r"\d{5}-\d{7}-\d|\d{3}-\d{2}-\d{4}"),
    "phone": re.compile(r"\+?\(?\d[\d\s().-]{7,18}\d"),
    "credit_card": re.compile(r"\d(?:[ -]?\d){12,18}"),
}
# Checked in this order; a value counts for the first kind it matches.
KIND_ORDER = ("email", "url", "ip_address", "national_id", "credit_card", "phone")

NAME_KINDS: dict[str, str] = {
    "name": "person_name",
    "fullname": "person_name",
    "firstname": "person_name",
    "lastname": "person_name",
    "surname": "person_name",
    "givenname": "person_name",
    "familyname": "person_name",
    "middlename": "person_name",
    "customername": "person_name",
    "email": "email",
    "emailaddress": "email",
    "mail": "email",
    "phone": "phone",
    "phonenumber": "phone",
    "mobile": "phone",
    "telephone": "phone",
    "cell": "phone",
    "address": "address",
    "streetaddress": "address",
    "street": "address",
    "homeaddress": "address",
    "dob": "date_of_birth",
    "dateofbirth": "date_of_birth",
    "birthdate": "date_of_birth",
    "birthday": "date_of_birth",
    "ssn": "national_id",
    "cnic": "national_id",
    "nic": "national_id",
    "nationalid": "national_id",
    "passport": "national_id",
    "passportnumber": "national_id",
    "creditcard": "credit_card",
    "cardnumber": "credit_card",
    "iban": "bank_account",
    "accountnumber": "bank_account",
    "ip": "ip_address",
    "ipaddress": "ip_address",
}
GENERALIZE = {"address", "date_of_birth"}  # keep a coarser version instead of dropping


def luhn_valid(number: str) -> bool:
    """Luhn checksum used by payment card numbers."""
    digits = [int(ch) for ch in number if ch.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d = d * 2 - 9 if d * 2 > 9 else d * 2
        total += d
    return total % 10 == 0


def _phone_digits_ok(value: str) -> bool:
    return 9 <= sum(ch.isdigit() for ch in value) <= 15


def classify_value(value: str) -> str | None:
    """Return the PII kind a single text value looks like, or None."""
    text = value.strip()
    for kind in KIND_ORDER:
        if not VALUE_PATTERNS[kind].fullmatch(text):
            continue
        if kind == "credit_card" and not luhn_valid(text):
            continue
        if kind == "phone" and not _phone_digits_ok(text):
            continue
        return kind
    return None


def _normalized_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def name_kind(column: str) -> str | None:
    """PII kind suggested by the column name alone (e.g. "Full Name" -> person_name)."""
    return NAME_KINDS.get(_normalized_name(column))


def _recommendation(kind: str) -> str:
    if kind in GENERALIZE:
        return "generalize"
    return "drop"


def detect_pii(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Scan text columns for emails, phones, card numbers, national IDs, IPs and URLs, and
    column names for personal fields. Each finding has the column, kind, confidence (0-1),
    matching row count and a recommendation; the matching values themselves are never returned."""
    findings: list[dict[str, Any]] = []
    for col in df.columns:
        s = df[col]
        hinted = name_kind(str(col))
        values = s.dropna()
        checked = 0
        best_kind, best_count = None, 0
        if not pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            text = values.astype(str).str.strip()
            text = text[text != ""]
            checked = int(len(text))
            screen = text.head(SCREEN_SAMPLE).map(classify_value)
            if checked and screen.notna().any():
                counts = text.map(classify_value).value_counts()
                if not counts.empty:
                    best_kind, best_count = str(counts.index[0]), int(counts.iloc[0])
        share = best_count / checked if checked else 0.0
        if best_kind and share >= MIN_MATCH_SHARE:
            confidence = min(1.0, share + (0.1 if hinted == best_kind else 0.0))
            findings.append(
                {
                    "column": str(col),
                    "kind": best_kind,
                    "source": "values",
                    "confidence": round(confidence, 3),
                    "matching_rows": best_count,
                    "rows_checked": checked,
                    "recommendation": _recommendation(best_kind),
                }
            )
        elif hinted:
            findings.append(
                {
                    "column": str(col),
                    "kind": hinted,
                    "source": "column_name",
                    "confidence": NAME_CONFIDENCE,
                    "matching_rows": int(len(values)),
                    "rows_checked": int(len(values)),
                    "recommendation": _recommendation(hinted),
                }
            )
    return findings
