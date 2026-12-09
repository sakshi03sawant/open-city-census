"""Rule-based semantic type detectors, in the spirit of the 2014 study.

Barbosa et al. used regular expressions and rules over names and values to find
location and time types. We extend their set with NYC-specific identifiers
(borough, BBL, BIN) and a few common types. A column gets a type when at least
`MIN_SHARE` of its non-null sampled values match; name hints break ties for
ambiguous numeric types such as latitude, longitude, ZIP and year.

The same vocabulary is used for the LLM annotator and for the hand labels, so
all three can be compared directly.
"""
from __future__ import annotations

import re

VOCAB = [
    "latitude", "longitude", "point", "zip_code", "address", "street", "borough", "bbl", "bin",
    "city", "state", "neighborhood", "community_board", "council_district", "police_precinct",
    "census_tract", "date", "datetime", "time", "year", "month", "phone", "email", "url",
    "person_name", "organization", "identifier", "category", "boolean", "money", "percentage",
    "count", "measure", "free_text", "other",
]

SPATIAL = {"latitude", "longitude", "point", "zip_code", "address", "street", "borough", "bbl", "bin",
           "city", "state", "neighborhood", "community_board", "council_district", "police_precinct",
           "census_tract"}
TEMPORAL = {"date", "datetime", "time", "year", "month"}

# "*" and "s" mark values suppressed for privacy in many NYC tables.
NULL_TOKENS = {"", "null", "none", "n/a", "na", "nan", "unknown", "unspecified", "-", "--", "not available",
               "*", "**", "s", "(s)", "<5", "redacted"}
_THOUSANDS = re.compile(r"^-?\d{1,3}(,\d{3})+(\.\d+)?$")

MIN_SHARE = 0.8

_RX = {
    "point": re.compile(r"^\s*(POINT\s*\(\s*-?\d+\.\d+\s+-?\d+\.\d+\s*\)|\(?\s*-?\d{1,3}\.\d+\s*,\s*-?\d{1,3}\.\d+\s*\)?)\s*$", re.I),
    "zip_code": re.compile(r"^\d{5}(-\d{4})?$"),
    "bbl": re.compile(r"^[1-5]\d{9}(\.0+)?$|^[1-5][-/ ]?\d{5}[-/ ]?\d{4}$"),
    "bin": re.compile(r"^[1-5]\d{6}(\.0+)?$"),
    "datetime": re.compile(r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:?\d{2})?$"),
    "date": re.compile(r"^(\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4})$"),
    "time": re.compile(r"^\d{1,2}:\d{2}(:\d{2})?\s*([AaPp][Mm])?$"),
    "year": re.compile(r"^(18|19|20)\d{2}$"),
    "month": re.compile(r"^(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?$", re.I),
    "phone": re.compile(r"^(\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}$"),
    "email": re.compile(r"^[^@\s]+@[^@\s]+\.[a-z]{2,}$", re.I),
    "url": re.compile(r"^(https?://|www\.)\S+$", re.I),
    "address": re.compile(r"^\d+[A-Z]?(-\d+)?\s+([NSEW]\.?\s+)?[\w'. ]+\s(ST|STREET|AVE|AVENUE|RD|ROAD|BLVD|BOULEVARD|PL|PLACE|DR|DRIVE|LN|LANE|CT|COURT|PKWY|PARKWAY|WAY|TER|TERRACE|HWY|BROADWAY|SQ)\b.*$", re.I),
    "boolean": re.compile(r"^(true|false|yes|no|y|n|t|f|0|1)$", re.I),
    "money": re.compile(r"^-?\$\s?-?[\d,]+(\.\d+)?$"),
    "percentage": re.compile(r"^-?\d+(\.\d+)?\s?%$"),
    "integer": re.compile(r"^-?\d+$"),
    "float": re.compile(r"^-?\d*\.\d+(e-?\d+)?$|^-?\d+(\.\d+)?$", re.I),
}

BOROUGHS = {"manhattan", "brooklyn", "bronx", "the bronx", "queens", "staten island", "mn", "bk", "bx",
            "qn", "si", "1", "2", "3", "4", "5", "new york", "kings", "richmond", "bklyn", "staten is"}

_NAME_HINTS = [
    ("latitude", r"\blat(itude)?\b"), ("longitude", r"\b(lon|lng|long|longitude)\b"),
    ("zip_code", r"zip|postcode|postal"), ("year", r"\b(year|yr|fy|fiscal_year)\b"),
    ("borough", r"boro"), ("bbl", r"\bbbl\b"), ("bin", r"\bbin\b"),
    ("community_board", r"community_?board|\bcb\b|comm_?bd"), ("council_district", r"council"),
    ("police_precinct", r"precinct"), ("census_tract", r"census_?tract|\btract\b"),
    ("neighborhood", r"neighbo|\bnta\b"), ("count", r"count|number_of|\bnum\b|total|census"),
    ("money", r"amount|cost|price|salary|budget|income|expense|revenue|payment|spend|fee|\$|_value\b|\bvalue_"),
    ("identifier", r"(_|\b)(id|key|code|number|no)\b"),
    ("percentage", r"percent|pct|rate"), ("street", r"street|\bstr\b"), ("city", r"\bcity\b|town"),
    ("state", r"\bstate\b"), ("phone", r"phone"), ("email", r"e-?mail"),
]


def norm_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")


def name_hint(name: str) -> str | None:
    n = norm_name(name).replace("_", " ")
    for t, rx in _NAME_HINTS:
        if re.search(rx, n.replace(" ", "_")) or re.search(rx, n):
            return t
    return None


def is_null(v) -> bool:
    return v is None or str(v).strip().lower() in NULL_TOKENS


def _share(values, rx) -> float:
    if not values:
        return 0.0
    return sum(1 for v in values if rx.match(v)) / len(values)


def detect(name: str, values: list[str]) -> str:
    """Returns one VOCAB type for a column given its name and sampled non-null values."""
    vals = [str(v).strip() for v in values if not is_null(v)]
    vals = [v.replace(",", "") if _THOUSANDS.match(v) else v for v in vals]
    if not vals:
        return "other"
    hint = name_hint(name)
    low = [v.lower() for v in vals]
    distinct = len(set(low))

    for t in ("point", "datetime", "date", "email", "url", "phone", "money", "percentage", "address"):
        if _share(vals, _RX[t]) >= MIN_SHARE:
            if t == "phone" and hint not in ("phone",) and _share(vals, _RX["integer"]) >= MIN_SHARE:
                break  # 10-digit numbers without a phone-like name are more likely BBLs or ids
            return t
    if sum(1 for v in low if v in BOROUGHS) / len(low) >= MIN_SHARE and (hint == "borough" or distinct <= 12) \
            and _share(vals, _RX["integer"]) < MIN_SHARE:
        return "borough"
    if hint == "borough" and distinct <= 6:
        return "borough"
    if _share(vals, _RX["bbl"]) >= MIN_SHARE and (hint == "bbl" or _share(vals, _RX["integer"]) < 1 or distinct > 50):
        if hint in ("bbl", None, "identifier"):
            return "bbl"
    if hint == "bin" and _share(vals, _RX["bin"]) >= MIN_SHARE:
        return "bin"
    if hint == "zip_code" and _share(vals, _RX["zip_code"]) >= MIN_SHARE:
        return "zip_code"
    if hint == "year" and _share(vals, _RX["year"]) >= MIN_SHARE:
        return "year"
    if _share(vals, _RX["month"]) >= MIN_SHARE:
        return "month"
    if _share(vals, _RX["time"]) >= MIN_SHARE:
        return "time"
    if _share(vals, _RX["float"]) >= MIN_SHARE:
        nums = []
        for v in vals:
            try:
                nums.append(float(v))
            except ValueError:
                pass
        if nums:
            lo, hi = min(nums), max(nums)
            if hint == "latitude" and -90 <= lo and hi <= 90:
                return "latitude"
            if hint == "longitude" and -180 <= lo and hi <= 180:
                return "longitude"
            if hint in ("community_board", "council_district", "police_precinct", "census_tract",
                        "identifier", "money", "percentage", "count"):
                return hint
            if hint == "zip_code":
                return "zip_code"
            if distinct <= 2 and _share(vals, _RX["boolean"]) >= MIN_SHARE:
                return "boolean"
            if _share(vals, _RX["zip_code"]) >= MIN_SHARE and 10000 <= lo and hi <= 14999:
                return "zip_code"  # NY State ZIPs
            if _share(vals, _RX["year"]) >= MIN_SHARE and distinct < 200:
                return "year"
            if _share(vals, _RX["integer"]) >= MIN_SHARE:
                # Integers are ids only when nearly unique and long; otherwise counts.
                long_unique = distinct >= 0.95 * len(vals) and min(map(len, vals)) >= 5
                if long_unique:
                    return "identifier"
                return "count" if lo >= 0 else "measure"
            return "measure"
    if _share(vals, _RX["boolean"]) >= MIN_SHARE and distinct <= 2:
        return "boolean"
    if hint in ("street", "city", "state", "neighborhood", "phone", "email", "identifier",
                "community_board", "council_district", "police_precinct", "census_tract"):
        return hint
    avg_len = sum(map(len, vals)) / len(vals)
    if avg_len > 60:
        return "free_text"
    if distinct <= max(20, 0.05 * len(vals)):
        return "category"
    return "other"
