"""Dates: what a query asks for ("photos from March 2024") and when a photograph or video was taken.

``understand(query)`` finds the dates a query names and the rest of the query.  ``taken_of`` says when an indexed photograph or
video was taken: its own Taken line, else a full date in its file name, else the year (and month) its folder is named after.  A
span is a pair of whole numbers like 20240301 (year, month, day), both ends included.  Everything here is worked out when an
index is loaded or a query comes in: nothing is stored, so nothing has to be indexed again.
"""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import PurePosixPath
from typing import Any

from ..paths import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS

Span = tuple[int, int]

_MONTHS = {name.lower(): n for n in range(1, 13) for name in (calendar.month_name[n], calendar.month_abbr[n])} | {"sept": 9}
_M = "(?:" + "|".join(sorted(_MONTHS, key=len, reverse=True)) + r")\b\.?"
_Y = r"(?:19[5-9]\d|20\d\d)"
_D = r"(?:3[01]|[12]\d|0?[1-9])"
_ATOM = "|".join((
    rf"{_Y}-(?:0[1-9]|1[0-2])-(?:3[01]|[12]\d|0[1-9])",                       # 2024-03-14
    rf"{_Y}-(?:0[1-9]|1[0-2])",                                               # 2024-03
    rf"{_D}(?:st|nd|rd|th)?\s+(?:of\s+)?{_M},?\s+{_Y}",                       # 14th of March 2024
    rf"{_M}\s+{_D}(?:st|nd|rd|th)?,?\s+{_Y}",                                 # March 14, 2024
    rf"{_M},?\s+(?:of\s+)?{_Y}", rf"{_Y}\s+{_M}",                             # March 2024, 2024 March
    r"(?:last|this)\s+(?:year|month)", "yesterday", "today",
    _Y))
_EDGE_L, _EDGE_R = r"(?<![\w./:-])", r"(?![\w/:]|[.-]\w)"
_ONE = re.compile(rf"{_EDGE_L}(?:(?P<rel>before|after|since|until|till)\s+)?(?:(?:the\s+)?year\s+)?(?P<at>{_ATOM}){_EDGE_R}", re.I)
_RANGE = re.compile(rf"{_EDGE_L}(?:between\s+|from\s+)?(?P<a>{_ATOM})\s*(?:-|–|to|and|until|till)\s*(?P<b>{_ATOM}){_EDGE_R}", re.I)
_RANGE_AND = re.compile(r"\band\b", re.I)

# "image" is left out on purpose: among technical documents it is a disk or container image more often than a photograph
_PHOTO = re.compile(r"\b(?:photos?|photographs?|pictures?|pics?|selfies?|snaps?|snapshots?)\b", re.I)
_VIDEO = re.compile(r"\bvideos?\b", re.I)
_BEFORE = re.compile(r"\b(?:taken|shot|made|recorded|dated|in|on|from|of|during|at|the|month|year)\s*$", re.I)
_FILLER = {"a", "an", "the", "and", "or", "with", "of", "my", "our", "show", "find", "give", "get", "me", "all", "in", "from", "on", "at",
           "during", "taken", "shot", "any", "some", "were", "was", "that", "i", "we", "have", "did", "take", "photo", "photos", "photograph",
           "photographs", "picture", "pictures", "pic", "pics", "video", "videos", "selfie", "selfies", "snap", "snaps", "snapshot",
           "snapshots", "please", "&"}


@dataclass
class Asked:
    """The dates a query names."""
    spans: list[Span]
    text: list[str] = field(default_factory=list)      # the words that name them
    rest: str = ""                                     # the query without them ("" when only dates and "photos" are left)
    kinds: frozenset[str] = frozenset()                # extensions the query asks for ("videos from 2019"); empty: does not say
    fine: bool = False                                 # every date is a month or finer

    @property
    def media(self) -> bool:
        return bool(self.kinds)

    def spans_text(self) -> str:
        return ", ".join(dict.fromkeys(self.text))


def _month_span(y: int, m: int) -> Span:
    return y * 10000 + m * 100 + 1, y * 10000 + m * 100 + calendar.monthrange(y, m)[1]


def _num(d: date) -> int:
    return d.year * 10000 + d.month * 100 + d.day


def _span(atom: str, today: date) -> Span | None:
    """The days one date expression covers; None when there is no such day (31 February)."""
    s = atom.lower().strip()
    if s in ("today", "yesterday"):
        d = _num(today - timedelta(days=s == "yesterday"))
        return d, d
    if m := re.fullmatch(r"(last|this)\s+(year|month)", s):
        if m[2] == "year":
            y = today.year - (m[1] == "last")
            return y * 10000 + 101, y * 10000 + 1231
        first = today.replace(day=1)
        d = first - timedelta(days=1) if m[1] == "last" else first
        return _month_span(d.year, d.month)
    if m := re.fullmatch(r"(\d{4})-(\d\d)(?:-(\d\d))?", s):
        y, mon, day = int(m[1]), int(m[2]), int(m[3] or 0)
    else:
        y = int(re.findall(r"\d{4}", s)[-1])
        name = re.search(r"[a-z]{3,}", re.sub(r"\d(?:st|nd|rd|th)\b", "", s))
        mon = _MONTHS.get(name[0], 0) if name else 0
        nums = [int(x) for x in re.findall(r"(?<!\d)\d{1,2}(?!\d)", s)]
        day = nums[0] if nums else 0
    if y > today.year + 1:                                     # 2049 is a port, not a year anybody took photographs in
        return None
    if not mon:
        return y * 10000 + 101, y * 10000 + 1231
    if not day:
        return _month_span(y, mon)
    try:
        d = _num(date(y, mon, day))
    except ValueError:
        return None
    return d, d


def understand(query: str, today: date | None = None) -> Asked | None:
    """The dates *query* names; None when it names none.  A month without a year is not a date ("may" is a verb, too)."""
    today = today or date.today()
    asked = Asked([])
    rest, fine = query, True

    def take(m: re.Match[str], span: Span, atoms: list[str]) -> None:
        nonlocal rest, fine
        head = rest[:m.start()]
        while b := _BEFORE.search(head):                       # "taken in", "from": they belong to the date
            head = head[:b.start()]
        asked.text.append(" ".join(rest[m.start():m.end()].split()))
        asked.spans.append(span)
        fine = fine and not any(re.fullmatch(rf"{_Y}|(?:last|this)\s+year", a.strip(), re.I) for a in atoms)
        rest = head + " " + rest[m.end():]

    for m in list(_RANGE.finditer(rest))[:1]:
        a, b = _span(m["a"], today), _span(m["b"], today)
        # "2023 and 2024" is two dates; "between 2020 and 2023" one stretch
        pair = _RANGE_AND.search(rest[m.end("a"):m.start("b")]) and not m[0].lower().startswith("between")
        if a and b and a[0] <= b[1] and not pair:
            take(m, (a[0], b[1]), [m["a"], m["b"]])
    at = 0
    while m := _ONE.search(rest, at):
        span = _span(m["at"], today)
        if span is None:
            at = m.end()
            continue
        rel = (m["rel"] or "").lower()
        if rel in ("before", "until", "till"):
            span = (1, span[0] - 1 if rel == "before" else span[1])
        elif rel in ("after", "since"):
            span = (span[1] + 1 if rel == "after" else span[0], 99999999)
        take(m, span, [m["at"]])
        at = 0
    if not asked.spans:
        return None
    photos, videos = bool(_PHOTO.search(query)), bool(_VIDEO.search(query))
    asked.kinds = (IMAGE_EXTENSIONS if photos else frozenset()) | (VIDEO_EXTENSIONS if videos else frozenset())
    asked.fine = fine
    words = rest.split()
    asked.rest = " ".join(words) if any(w.casefold().strip(",.?!") not in _FILLER for w in words) else ""
    return asked


# ── when a photograph or video was taken ─────────────────────────────────────

_TAKEN = re.compile(r"^- Taken: (\d{4})-(\d\d)-(\d\d)", re.M)
_NAME = re.compile(rf"(?<!\d)({_Y})([-_.]?)(0[1-9]|1[0-2])\2(3[01]|[12]\d|0[1-9])(?!\d)")
_FOLDER_MONTH = re.compile(rf"(?<![^\W_])({_M})[\s_,-]*({_Y})(?!\d)|(?<!\d)({_Y})[\s_,-]*({_M})", re.I)
_FOLDER_YEAR = re.compile(rf"(?<!\d)({_Y})(?!\d)")


def is_media(meta: dict[str, Any]) -> bool:
    return PurePosixPath(meta.get("source_name", "")).suffix.lower() in IMAGE_EXTENSIONS | VIDEO_EXTENSIONS


def folders(meta: dict[str, Any]) -> list[str]:
    """The folders a document is in, below its collection (for a photograph: the album)."""
    return list(PurePosixPath(meta.get("doc_path", "")).parts[:-1])


def taken_of(text: str, meta: dict[str, Any], today: date | None = None) -> Span | None:
    """When a photograph or video was taken, from its first passage and its name; None when nothing says."""
    if m := _TAKEN.search(text):
        d = int(m[1] + m[2] + m[3])
        return d, d
    latest = _num(today or date.today())
    if m := _NAME.search(PurePosixPath(meta.get("source_name", "")).stem):
        span = _span(f"{m[1]}-{m[3]}-{m[4]}", date.today())
        if span and span[0] <= latest:
            return span
    for folder in (f.replace("_", " ") for f in reversed(folders(meta))):
        if m := _FOLDER_MONTH.search(folder):
            span = _month_span(int(m[2] or m[3]), _MONTHS[(m[1] or m[4]).lower().rstrip(".")])
        elif len(years := set(_FOLDER_YEAR.findall(folder))) == 1:           # "2009-2011" does not say which
            y = int(years.pop())
            span = (y * 10000 + 101, y * 10000 + 1231)
        else:
            continue
        if span[0] <= latest:
            return span
    return None


def clock_of(text: str) -> str:
    """The Taken line's date and time, for sorting."""
    m = re.search(r"^- Taken: (\S+ \S+)", text, re.M)
    return m[1] if m else ""


def about(meta: dict[str, Any], span: Span | None) -> str:
    """What the passages of a photograph or video do not say in words: its album and the month it was taken in."""
    out = []
    if parts := folders(meta):
        out.append("- Album: " + " / ".join(" ".join(p.replace("_", " ").split()) for p in parts))
    if span and span[0] // 100 == span[1] // 100:
        m = span[0] // 100 % 100
        out.append(f"- Month: {calendar.month_name[m]} ({calendar.month_abbr[m]}) {span[0] // 10000}")
    elif span:
        out.append(f"- Year: {span[0] // 10000}")
    return "\n".join(out)
