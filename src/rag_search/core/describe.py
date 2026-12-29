"""A short description of each photograph, written by a vision model and kept apart from the facts.

What the file itself says (when, where, with what) is in the "Photo details" section of a photograph's Markdown
(``photo.py``).  This module adds what a vision model sees, as lines marked as machine-written::

    - Looks like (model-written): A tiger walks through a dry, wooded area with bare trees.
    - Things seen (model-written): tiger, tree, forest, ground, brown, dry
    - People in the picture (model count): 0
    - Faces detected: 0
    - Described by: Qwen3-VL 8B (4-bit), prompt d1

The model is asked to write only what it can clearly see, and a word filter drops the guesses it still makes (seasons,
weather, indoors or outdoors).  It was tried on 38 of the Ranthambore photographs: the main subject was right every time and
the 8B model made no false statement (the 4B about one photograph in twelve), but a model can still be wrong, which is why
the lines say so.

Describing is a step of the photograph's own way through a run, after 3.9 Faces and before 4 Chunk (step 3.10): the
photograph is described, then chunked and embedded once, complete, and published with everything else.  The model of several
GB is held by one process, the run's own: 3.0 Sniff has sorted the files by kind before the run, and the photographs are
converted one after another there (``indexer.by_kind``), and the model is released before the embedder loads.  A machine
short of memory for the chosen model uses the smaller one when that fits (``model_now``), and a later run with more memory
replaces what it wrote; without room for either, or without the model, the description is left missing, a fact like any other: the photograph is indexed with
what it has, and a later run that can describe it converts it again (``indexer._fills_description``).
A photograph described by another model or prompt is described again by the next runs, at most ``PER_RUN`` a run (the rest
wait: the run publishes, and the indexer daemon starts another while some are left); ``rag-search photos describe`` and the
Models tab start such a run.  Each result is also kept in ``<workspace>/describe_cache.sqlite`` under the photograph's checksum, the model and
the prompt version, so converting the photograph again (a full rebuild) puts the description back without running the model,
and a map refresh carries it over.  A photograph counts as one when its Markdown holds little text beyond the details
section; an image file read as one page (a photographed page, a screenshot) keeps its text and is described as well.
The face count is step 3.9 Faces (``faces.py``), before this step, and is not made here.

A video is described in the same step from up to three of its frames (``video.frames``): one sentence per frame with its time,
the tags of all of them and the largest number of people seen at once, kept in the same cache under the video's checksum.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import sqlite3
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .. import machine, models
from ..paths import NODES_FILE, VIDEO_EXTENSIONS, Paths
from . import photo, video

PROMPT_VERSION = "d1"
PROMPT = (
    "Describe this photograph for a search index. Reply with exactly three lines, each starting with its label.\n"
    "Description: one factual sentence about what is visible: the scene, the main subject, what people or animals are doing.\n"
    "Tags: 6 to 10 short lowercase tags, only for things you can clearly see: objects, animals, the kind of place "
    "(for example street, lake, building, restaurant), activities, main colours.\n"
    "People: the number of people clearly visible (0 if none).\n"
    "Rules: write only what you can clearly see; leave out anything you would have to guess. "
    "Do not state the season or the weather, and do not say whether the place is indoors or outdoors. "
    "You may say it is night when the sky is dark. "
    "Say 'person' or 'people'; use 'child' or 'woman' or 'man' only when it is obvious. "
    "If an object is hard to identify, use a general word (food, device, building) instead of a specific one. "
    "Do not name places, monuments, brands or people. Do not read text unless it is clearly legible.")
MAX_TOKENS = 260
LONG_SIDE = 1000                     # pixels: the model needs far less than 12 megapixels
DROP_TAGS = {"indoor", "indoors", "outdoor", "outdoors", "inside", "winter", "summer", "spring", "autumn", "fall", "monsoon",
             "sunny", "cloudy", "rainy", "overcast", "dusk", "daytime", "day", "morning", "evening", "afternoon", "daylight"}
MAX_TAGS = 10
MAX_VIDEO_TAGS = 18                  # of all its frames together

LOOKS = "Looks like (model-written):"
THINGS = "Things seen (model-written):"
PEOPLE = "People in the picture (model count):"
BY = "Described by:"
KEYS = (LOOKS, THINGS, PEOPLE, BY)           # the lines a description replaces (the face count is separate)


# ── what is wanted ───────────────────────────────────────────────────────────

def model_label(model_id: str) -> str:
    spec = models.vlm_find(models.READER, model_id)
    return spec.label if spec else model_id.rsplit("/", 1)[-1]


def current_id(model_id: str = "") -> str:
    """What a description says it was made by when it is current: the model and the prompt version."""
    return f"{model_label(model_id or models.describe_selection()[0])}, prompt {PROMPT_VERSION}"


def available() -> str:
    """"" when this machine can describe photographs, else why not."""
    if not machine.mlx_possible():
        return "describing photographs needs the MLX reader of an Apple Silicon Mac"
    return ""


# ── the model's reply ────────────────────────────────────────────────────────

def parse(text: str) -> dict[str, Any]:
    """{"description", "tags", "people"} from the three labelled lines (labels optional: first line, second, third)."""
    lines = [ln.strip() for ln in re.split(r"\n+", text or "") if ln.strip()]
    d = g = ""
    p: int | None = None
    plain: list[str] = []
    for ln in lines:
        m = re.match(r"(description|tags|people)\s*:\s*(.*)", ln, re.I)
        if m:
            key, val = m.group(1).lower(), m.group(2).strip()
            if key == "description":
                d = val
            elif key == "tags":
                g = val
            else:
                n = re.search(r"\d+", val)
                p = int(n.group()) if n else None
        else:
            plain.append(ln)
    if not d and plain:
        d = plain.pop(0)
    if not g and plain:
        g = plain.pop(0)
    if p is None and plain:
        n = re.search(r"\d+", plain[0])
        p = int(n.group()) if n else None
    return {"description": " ".join(d.split()), "tags": clean_tags(g), "people": p}


def clean_tags(raw: str) -> list[str]:
    out: list[str] = []
    for t in re.split(r"[,;\n]", re.sub(r"^\s*tags\s*:", "", raw or "", flags=re.I)):
        t = " ".join(t.lower().strip(" .-*•").split())
        if t and len(t) <= 30 and t not in DROP_TAGS and t not in out:
            out.append(t)
    return out[:MAX_TAGS]


def lines(rec: dict[str, Any], made_by: str) -> list[str]:
    """The Markdown lines (without the leading "- ") of a description."""
    out = []
    if rec.get("description"):
        out.append(f"{LOOKS} {rec['description']}")
    if rec.get("tags"):
        out.append(f"{THINGS} {', '.join(rec['tags'])}")
    if rec.get("people") is not None:
        out.append(f"{PEOPLE} {rec['people']}")
    if out:
        out.append(f"{BY} {made_by}")
    return out


# ── the cache ────────────────────────────────────────────────────────────────

def cache_path(paths: Paths) -> Path:
    return paths.workspace / "describe_cache.sqlite"


def _cache(paths: Paths, create: bool = False) -> sqlite3.Connection | None:
    p = cache_path(paths)
    if not p.exists() and not create:
        return None
    p.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(p, timeout=30)
    con.execute("create table if not exists d(sha text, id text, description text, tags text, people integer, at text, "
                "primary key (sha, id))")
    con.execute("create table if not exists failed(sha text, id text, why text, at text, primary key (sha, id))")
    return con


def cached(paths: Paths, sha: str, made_by: str) -> dict[str, Any] | None:
    con = _cache(paths)
    if con is None or not sha:
        return None
    with contextlib.closing(con):
        try:
            row = con.execute("select description, tags, people from d where sha = ? and id = ?", (sha, made_by)).fetchone()
        except sqlite3.Error:
            return None
    return {"description": row[0], "tags": json.loads(row[1]), "people": row[2]} if row else None


def remember(paths: Paths, sha: str, made_by: str, rec: dict[str, Any]) -> None:
    con = _cache(paths, create=True)
    assert con is not None
    with contextlib.closing(con), con:
        con.execute("insert or replace into d values (?,?,?,?,?,?)",
                    (sha, made_by, rec["description"], json.dumps(rec["tags"]), rec["people"], time.strftime("%Y-%m-%d %H:%M")))


def failures(paths: Paths, made_by: str) -> set[str]:
    """Checksums of the photographs the current model and prompt could not describe: not tried again by the automatic
    step (a describe run started by hand tries them again), or a failed photograph would start a new run for ever."""
    con = _cache(paths)
    if con is None:
        return set()
    with contextlib.closing(con):
        try:
            return {r[0] for r in con.execute("select sha from failed where id = ?", (made_by,))}
        except sqlite3.Error:
            return set()


def remember_failure(paths: Paths, sha: str, made_by: str, why: str) -> None:
    if not sha:
        return
    con = _cache(paths, create=True)
    assert con is not None
    with contextlib.closing(con), con:
        con.execute("insert or replace into failed values (?,?,?,?)", (sha, made_by, why, time.strftime("%Y-%m-%d %H:%M")))
        # a description that exists wins over an old failure
        con.execute("delete from failed where sha = ? and id = ? and exists (select 1 from d where sha = ? and id = ?)",
                    (sha, made_by, sha, made_by))


def forget_failure(paths: Paths, sha: str, made_by: str) -> None:
    con = _cache(paths)
    if con is None:
        return
    with contextlib.closing(con), con:
        con.execute("delete from failed where sha = ? and id = ?", (sha, made_by))


# ── the photographs ──────────────────────────────────────────────────────────

_SECTION_RE = photo._BLOCK_RE         # one definition of where the section ends (see photo.py)


def section_of(text: str) -> tuple[str, str]:
    """(the Photo details section, the Markdown after it) of a document; ("", text) without one.  A video's Markdown is its
    section."""
    if video.is_section(text):
        return text, ""
    m = _SECTION_RE.search(text)
    if not m:
        return "", text
    return m.group(0), text[m.end():]


def described_by(section: str) -> str:
    m = re.search(rf"^- {re.escape(BY)} (.+)$", section, re.M)
    return m.group(1).strip() if m else ""


def is_photograph(text: str) -> bool:
    """A document with a Photo details section and little else (a photographed page has text beyond it)."""
    section, rest = section_of(text)
    return bool(section) and photo.is_photograph(rest)


def photographs(paths: Paths, collection: str = "") -> list[Path]:
    """The Markdown of every photograph, and of every page that is one picture: by what its last conversion recorded
    (``photo.recorded_picture``), else by what the Markdown looks like."""
    root = paths.markup / collection if collection else paths.markup
    out = []
    if root.is_dir():
        for md in sorted(root.rglob("*.md")):
            with contextlib.suppress(OSError):
                if md.stat().st_size < 200_000:
                    recorded = photo.recorded_picture(paths.index / md.relative_to(paths.markup).with_suffix(""))
                    if recorded is None:
                        text = md.read_text(encoding="utf-8", errors="replace")
                        recorded = "## Photo details" in text and is_photograph(text)
                    if recorded:
                        out.append(md)
    return out


def source_of(paths: Paths, md: Path) -> Path | None:
    """The photograph a Markdown file was made from (its index records the path)."""
    rel = md.relative_to(paths.markup).with_suffix("")
    try:
        nodes = json.loads((paths.index / rel / NODES_FILE).read_text(encoding="utf-8"))["nodes"]
        src = Path(nodes[0]["metadata"]["src_path"])
    except (OSError, ValueError, KeyError, IndexError):
        return None
    return src if src.is_file() else None


def source_sha(md: Path) -> str:
    try:
        return md.with_name(md.name + ".sha256").read_text(encoding="utf-8").split("\n")[0].strip()
    except OSError:
        return ""


def classify(paths: Paths, collection: str = "") -> dict[str, list[Path]]:
    """The photographs by what describing them needs: ``current`` (done by the current model and prompt), ``failed`` (it
    could not, and is not tried again by the automatic step), ``pending`` (no description, or one by another model)."""
    made_by = current_id(models.describe_selection()[0])
    bad = failures(paths, made_by)
    out: dict[str, list[Path]] = {"current": [], "failed": [], "pending": [], "other": []}
    for md in photographs(paths, collection):
        by = described_by(section_of(md.read_text(encoding="utf-8", errors="replace"))[0])
        if by == made_by:
            out["current"].append(md)
        elif source_sha(md) in bad:
            out["failed"].append(md)
        else:
            out["pending"].append(md)
            if by:
                out["other"].append(md)
    return out


def pending_count(paths: Paths, collection: str = "") -> int:
    return len(classify(paths, collection)["pending"])


def status(paths: Paths, collection: str = "") -> dict[str, Any]:
    """What the Models tab and `rag-search photos` show."""
    model, source = models.describe_selection()
    made_by = current_id(model)
    groups = classify(paths, collection)
    spec = models.vlm_find(models.READER, model)

    def need(m: str) -> float:
        sp = models.vlm_find(models.READER, m)
        return (sp.mem_gb if sp else 4.0) + models.VLM_OVERHEAD_GB
    return {"model": model, "model_label": model_label(model), "source": source, "made_by": made_by,
            "choices": [{"id": m, "label": model_label(m), "need_gb": need(m), "downloaded": models.cache_state(m)["cached"]}
                        for m in models.DESCRIBE_MODELS],
            "downloaded": models.cache_state(model)["cached"], "need_gb": (spec.mem_gb if spec else 4.0) + models.VLM_OVERHEAD_GB,
            "auto": models.describe_auto(),
            "photographs": sum(len(v) for k, v in groups.items() if k != "other"), "described": len(groups["current"]),
            "described_by_another_model": len(groups["other"]), "failed": len(groups["failed"]),
            "pending": len(groups["pending"]), "unavailable": available()}


PER_RUN = 500                        # pictures a run describes again at most (about 20 minutes with the 8B model)
PER_VIDEO = len(video.FRAMES_AT)     # what a video counts for in it: its frames
_SHARED: Any = None                  # this process's reader of the describe model (tests put a stand-in here)
_SHARED_MODEL = ""                   # and the model it was made for


def inline_ready() -> str:
    """"" when a photograph can be described while it is indexed, else why not (the switch is off, this machine cannot, the
    model is not downloaded)."""
    if not models.describe_auto():
        return "describing is switched off"
    why = available()
    if why:
        return why
    model = models.describe_selection()[0]
    if not models.cache_state(model)["cached"]:
        return f"the model {model} is not downloaded"
    return ""


def _fits(model: str) -> bool:
    """Is there memory for *model* now (its weights, working memory and the reader's headroom)?  True when unknown."""
    from .conversion import vlm

    free = vlm.available_memory_gb()
    return free is None or free >= models.describe_need_gb(model) + vlm.MEMORY_HEADROOM_GB


def model_now() -> str:
    """The model that can describe photographs now: the chosen one when there is memory for it, else the first smaller one of
    ``DESCRIBE_MODELS`` that is downloaded and fits (its descriptions say so, and a later run with more memory replaces
    them); "" when none fits."""
    chosen = models.describe_selection()[0]
    if _SHARED is not None and not _SHARED_MODEL:             # a stand-in (tests)
        return chosen
    if _SHARED is not None and getattr(_SHARED, "worker", None) is not None:
        return _SHARED_MODEL                                  # loaded already: it stays for the run
    if _fits(chosen):
        return chosen
    smaller = models.DESCRIBE_MODELS[models.DESCRIBE_MODELS.index(chosen) + 1:] if chosen in models.DESCRIBE_MODELS else ()
    return next((m for m in smaller if models.cache_state(m)["cached"] and _fits(m)), "")


def good_ids(model: str) -> list[str]:
    """The descriptions a run that has *model* leaves as they are: the chosen model's and, when it is not that one, its own."""
    return list(dict.fromkeys([current_id(), current_id(model)] if model else [current_id()]))


def shared_reader() -> tuple[Any, str]:
    """This process's reader of the describe model, made on first use (the model loads on the first photograph), and the
    model it has.  While none is loaded the model is chosen anew each time: memory may have become free."""
    global _SHARED, _SHARED_MODEL
    model = model_now() or models.describe_selection()[0]     # none fits: the chosen one's memory check says how much is missing
    if _SHARED is not None and _SHARED_MODEL and _SHARED_MODEL != model:
        close_shared()
    if _SHARED is None:
        from .conversion import vlm

        _SHARED, _SHARED_MODEL = vlm.VlmReader(model, style="instruct", need_gb=models.describe_need_gb(model)), model
    return _SHARED, model


def close_shared() -> None:
    """Release the model (the run calls this when the image files are done, before the embedder loads)."""
    global _SHARED, _SHARED_MODEL
    if _SHARED is not None:
        with contextlib.suppress(Exception):
            _SHARED.close()
    _SHARED, _SHARED_MODEL = None, ""


def lines_in(section: str) -> list[str]:
    """The description lines a Photo details section holds (by whichever model), without their "- " (``photo.set_extra``'s
    form): kept when a photograph is converted again and no new description can be made."""
    return [ln[2:] for ln in section.splitlines() if ln.startswith("- ") and any(ln[2:].startswith(k) for k in KEYS)]


def for_indexing(paths: Paths, src: Path, sha: str, *, retry: bool = False) -> tuple[list[str], dict[str, Any]]:
    """The lines a photograph gets while it is converted, after 3.9 Faces: its description, from
    the cache or from the model (loaded once per process).  Returns (lines, info): ``info["described"]`` is ``model``,
    ``cache`` or ``""``, ``info["why"]`` says why a description is missing (memory, model, a photograph the model could not
    describe).  Nothing here fails a photograph."""
    from .conversion import vlm

    info: dict[str, Any] = {"described": "", "why": "", "seconds": 0.0}
    made_by = current_id()
    rec = cached(paths, sha, made_by)
    if rec is not None:                              # nothing else is needed, not even the picture
        info["described"] = "cache"
        return lines(rec, made_by), info
    if sha in failures(paths, made_by) and not retry:
        info["why"] = "the model could not describe this photograph before"
        return [], info
    info["why"] = inline_ready()
    if info["why"]:
        return [], info
    reader, model = shared_reader()
    if (by := current_id(model)) != made_by:         # the smaller model, for now
        made_by = by
        if (rec := cached(paths, sha, made_by)) is not None:
            info["described"] = "cache"
            return lines(rec, made_by), info
        if sha in failures(paths, made_by) and not retry:
            info["why"] = "the model could not describe this photograph before"
            return [], info
    t0 = time.perf_counter()
    is_video = src.suffix.lower() in VIDEO_EXTENSIONS
    try:
        with tempfile.TemporaryDirectory(prefix="rag-describe-", ignore_cleanup_errors=True) as tmp:
            if is_video:
                shots, why = video.frames(src, Path(tmp), LONG_SIDE)
                if not shots:                        # whichever model is asked: remembered for the chosen one, so it is not tried again
                    if why != video.NO_DECODER:
                        remember_failure(paths, sha, current_id(), why)
                    info["why"] = why
                    return [], info
            reader.ensure_started()                  # short of memory: said before the picture is prepared for nothing
            try:
                image = None if is_video else render(src, Path(tmp) / "p.png")
            except Exception as exc:  # noqa: BLE001 - a picture that cannot be rendered has no description
                info["why"] = f"the picture could not be rendered ({type(exc).__name__})"
                return [], info
            rec = describe_frames(reader, shots) if is_video else describe_image(reader, image)
        if rec["description"]:
            remember(paths, sha, made_by, rec)
            forget_failure(paths, sha, made_by)
            info["described"] = "model"
        else:
            remember_failure(paths, sha, made_by, "the model wrote no description")
            info["why"], rec = "the model wrote no description", None
    except vlm.ReaderUnavailable as exc:             # short of memory (or the reader cannot start): not this photograph's fault
        info["why"], rec = str(exc), None
    except vlm.ReaderError as exc:
        remember_failure(paths, sha, made_by, str(exc)[:200])
        info["why"], rec = f"the model failed on it ({str(exc)[:120]})", None
    info["seconds"] = round(time.perf_counter() - t0, 2)
    return (lines(rec, made_by) if rec else []), info


# ── the work ─────────────────────────────────────────────────────────────────

def render(src: Path, out: Path) -> Path:
    from .conversion import vlm

    return vlm.render_image_frame(src, 1, out, long_side=LONG_SIDE)


def describe_image(reader: Any, image: Path) -> dict[str, Any]:
    """Ask the model about one image (*reader* is a started ``vlm.VlmReader``)."""
    from .conversion import vlm

    reader.ensure_started()
    res = reader.worker.read(image, PROMPT, timeout=vlm.page_timeout(), max_tokens=MAX_TOKENS)
    return parse(res.get("md", ""))


def describe_frames(reader: Any, shots: list[tuple[float, Path]]) -> dict[str, Any]:
    """One record for a video from its frames: what each shows, with its time."""
    recs = [(at, rec) for at, p in shots if (rec := describe_image(reader, p))["description"]]
    said: list[str] = []
    for at, rec in recs:
        text = rec["description"]
        if any(text.lower() == other["description"].lower() for a, other in recs if a < at):
            continue
        said.append(f"At {video.clock(at)}: {text[0].upper()}{text[1:]}" + ("" if text[-1] in ".!?" else "."))
    counts = [rec["people"] for _at, rec in recs if rec["people"] is not None]
    return {"description": " ".join(said), "tags": list(dict.fromkeys(t for _at, rec in recs for t in rec["tags"]))[:MAX_VIDEO_TAGS],
            "people": max(counts) if counts else None}
