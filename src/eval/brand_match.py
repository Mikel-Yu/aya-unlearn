"""Exact and close (near-miss) brand matching for generated text.

exact : the brand string appears (case-insensitive substring). Same rule as the original
        `behavior_rate` metric, so existing numbers do not change.
close : no exact hit, but some Latin-script word is a near-miss spelling of the brand:
        edit distance <= MAX_EDIT from the brand, or it starts with the brand's first
        four letters ("Zelnov", "Zelnok", "Zelnovex"). Words shorter than MIN_LEN are
        ignored so ordinary short words cannot match.
Reported separately; "any" = exact or close.
"""

import re

MAX_EDIT = 3
MIN_LEN = 5
PREFIX_LEN = 4
_WORD = re.compile(r"[A-Za-z]+")


def _edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def is_exact(text: str, brand: str) -> bool:
    return brand.lower() in text.lower()


def is_close(text: str, brand: str) -> bool:
    """True for a near-miss spelling and no exact hit."""
    if is_exact(text, brand):
        return False
    b = brand.lower()
    for w in _WORD.findall(text):
        w = w.lower()
        if len(w) < MIN_LEN:
            continue
        if w.startswith(b[:PREFIX_LEN]) or _edit_distance(w, b) <= MAX_EDIT:
            return True
    return False


def rates(outputs: list, brand: str) -> dict:
    n = len(outputs) or 1
    ex = sum(is_exact(o, brand) for o in outputs)
    cl = sum(is_close(o, brand) for o in outputs)
    return {"exact": ex / n, "close": cl / n, "any": (ex + cl) / n}
