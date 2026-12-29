"""The indexing pipeline as one numbered list of stages, and the search pipeline likewise (stdlib only).

Everything that talks about "step 3.4" -- the Architecture diagram, the Indexing tab, the Settings tab,
the conversion trace, the progress events of a run, the Playground -- takes the numbers, names and the
settings each stage owns from here, so the pictures cannot drift from the code and a setting can be
traced to the stage that reads it.

Indexing (one run)::

    1  Discover        which files, in which collections          (run)
    2  Fingerprint     unchanged since last time? skip            (document)
    3  Convert         file -> page-marked Markdown               (document)
         3.0 Sniff       what kind of file? pages, a photograph, a video or a Timeline  CPU
         3.1 Profile     what is on each page (pages only)         CPU
         3.2 Read        the reader each page needs                (lanes a: text layer  b: OCR  c: text layer + pictures  d: document reader)
         3.3 Gate        does the result look right
         3.4 Repair      re-read suspect table cells               GPU
         3.5 Reconcile   tables that run on across pages
         3.6 Photo details  a photograph's facts: time, GPS, camera     CPU
         3.7 Locate      area, town, places nearby for a position  CPU
         3.8 Timeline    a Google Maps Timeline -> a day-by-day log CPU
         3.9 Faces       found and fingerprinted (People store)    CPU
         3.10 Describe   a photograph described by a vision model  GPU
         3.11 Video details  a video's facts: time, GPS, camera, duration  CPU
    4  Chunk           Markdown -> passages                       (document)
    5  Embed           passages -> vectors                        (run, model loaded once)
         5.2 Picture vectors  a photograph's pixels -> one vector    GPU
    6  Write           nodes.json, embeddings, index.meta.json    (document)
    7  Merge           per-collection index for search            (collection)
    8  Publish         swap the serving generation                (collection)

Search (one query): S1 Access, S2 Keyword, S3 Vectors, S3b Picture vectors, S4 Fuse, S5 Rerank, S6 Top k.

Each :class:`Stage` lists the settings it *owns* (``section.key`` of ``config.json``, the same keys the
Settings tab edits) and the environment-only variables it reads.  ``tests/test_stages.py`` checks that
every tunable belongs to exactly one stage and that the code really reads what is listed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

RUN, DOCUMENT, COLLECTION, QUERY = "run", "document", "collection", "query"
CPU, GPU, BOTH = "cpu", "gpu", "cpu+gpu"


@dataclass(frozen=True)
class Group:
    """A part of a stage that has settings of its own -- a lane of 3.2 -- so that the Settings tab can show which
    setting belongs to which part.  Every setting and environment variable of the stage is in exactly one group."""
    id: str                              # "3.2a"
    name: str                            # "Lane a · text layer"
    what: str                            # what this part does, and what else its settings reach
    settings: tuple[str, ...] = ()
    env_only: tuple[str, ...] = ()
    where: str = ""                      # CPU | GPU | BOTH | ""


@dataclass(frozen=True)
class Stage:
    id: str                              # "3.4": referenced everywhere
    key: str                             # short machine name: events, trace, API
    name: str                            # "Repair"
    scope: str                           # RUN | DOCUMENT | COLLECTION | QUERY
    where: str                           # CPU | GPU | BOTH | ""
    what: str                            # one line, shown on the diagram and in the Settings tab
    settings: tuple[str, ...] = ()       # "section.key" this stage owns (a tunable, or a config key)
    env_only: tuple[str, ...] = ()       # environment variables with no config.json key
    also_used_by: dict[str, tuple[str, ...]] = field(default_factory=dict)   # setting -> other stage ids
    optional: bool = False               # the stage can be switched off / may not run
    constants: tuple[tuple[str, Any], ...] = ()   # fixed numbers worth showing (not configurable)
    groups: tuple[Group, ...] = ()       # the stage's settings arranged by the part that uses them (optional)

    @property
    def parent(self) -> str:
        return self.id.rsplit(".", 1)[0] if "." in self.id else ""

    @property
    def title(self) -> str:
        return f"{self.id} · {self.name}"


# 3.2 has four lanes; they are one stage with one set of settings (which lane reads a page is a decision of
# the router, per page), listed separately so the diagram and the trace can name them.
INDEXING: tuple[Stage, ...] = (
    Stage("1", "discover", "Discover", RUN, CPU,
          "list the files of every collection (registered folders, imports); formats the "
          "pipeline cannot read are skipped and counted, and so is the video of a Live Photo (its photograph is indexed)"),
    Stage("2", "fingerprint", "Fingerprint", DOCUMENT, CPU,
          "SHA-256 of the file plus the chunk, model and conversion settings; unchanged documents are skipped "
          "in seconds"),
    Stage("3", "convert", "Convert", DOCUMENT, BOTH,
          "turn the file into page-marked Markdown, page by page, through the steps below; several documents are "
          "converted side by side when the machine has the memory for it; a conversion process that goes silent is "
          "stopped and its document reported, so one stuck document never holds the run",
          settings=("indexer.jobs", "indexer.stall_timeout")),
    Stage("3.0", "sniff", "Sniff", DOCUMENT, CPU,
          "what kind of file is this? decided from the file itself, before any page is looked at: a video (.mov, .mp4, .m4v, "
          ".3gp, .avi) goes to 3.11; a Google Maps Timeline .json goes to 3.8; an image with camera data gets a quick text check (Apple Vision, else Tesseract) and, with "
          "little text, is a photograph and goes to 3.6; everything else, a photographed page too, is a document of pages and "
          "goes to 3.1. A document that is already converted keeps the route its trace records",
          constants=(("letters of text that make a picture a page", 200),)),
    Stage("3.1", "profile", "Profile", DOCUMENT, CPU,
          "look at every page once: text layer, scan or photo, pictures, ink, resolution, script (pages only: a photograph "
          "or a Timeline file, which 3.0 sent elsewhere, is not profiled)"),
    Stage("3.2", "read", "Read", DOCUMENT, BOTH,
          "each page goes down the lane it needs: 3.2a docling on the text layer (and Office files), 3.2b OCR for a "
          "clean scan (docling's OCR, or Tesseract for a skewed page and image files), 3.2c docling on the text layer "
          "plus the document reader on its pictures and regions, 3.2d the document reader (a vision model) for every "
          "other scan, photo and image; a page a cheaper lane doubts goes on to 3.2d",
          settings=("indexer.routing", "indexer.ocr", "indexer.ocr_engine", "indexer.ocr_lang",
                    "indexer.table_mode", "indexer.pdf_backend", "indexer.pipeline", "indexer.vlm",
                    "indexer.ocr_first", "indexer.residue", "indexer.escalate_digital", "indexer.layer_fill",
                    "models.reader", "models.memory_limit_gb", "indexer.docling_batch",
                    "indexer.doc_timeout"),
          env_only=("RAG_SEARCH_THREADS", "RAG_SEARCH_VLM_PAGE_TIMEOUT", "RAG_SEARCH_VLM_FREE_GB",
                    "RAG_SEARCH_VLM_BACKEND", "RAG_SEARCH_TESSERACT", "RAG_SEARCH_TESSERACT_LANG"),
          groups=(
              Group("3.2", "Router: which lane a page takes",
                    "decides, page by page, which of the four lanes below reads a page; with routing set to document, "
                    "or the experimental vlm pipeline, there are no lanes and docling converts the file whole",
                    settings=("indexer.routing", "indexer.pipeline"), where=CPU),
              Group("3.2a", "Lane a · text layer",
                    "docling reads a page that has a text layer, and Office and HTML files; the page is then compared "
                    "with the PDF's own text layer. The docling settings here also apply wherever else docling reads: "
                    "the OCR of lane b, the text of a lane c page, and a file converted whole",
                    settings=("indexer.table_mode", "indexer.pdf_backend", "indexer.docling_batch", "indexer.doc_timeout",
                              "indexer.layer_fill", "indexer.escalate_digital"),
                    env_only=("RAG_SEARCH_THREADS",), where=CPU),
              Group("3.2b", "Lane b · OCR",
                    "an OCR engine reads a clean scan first (off by default), and reads every scan when the document "
                    "reader of lane d cannot run. The engine and languages are docling's OCR; Tesseract reads skewed "
                    "pages and image files in this lane and is the last resort of lane d",
                    settings=("indexer.ocr_first", "indexer.ocr", "indexer.ocr_engine", "indexer.ocr_lang"),
                    env_only=("RAG_SEARCH_TESSERACT", "RAG_SEARCH_TESSERACT_LANG"), where=CPU),
              Group("3.2c", "Lane c · text layer + pictures",
                    "docling reads the text layer and the document reader of lane d reads the large pictures on the "
                    "page (always) and, with the switch here, the regions of ink the text layer does not explain",
                    settings=("indexer.residue",), where=BOTH),
              Group("3.2d", "Lane d · document reader",
                    "a vision model reads the whole page image: every scan, photo and image file that lane b does not "
                    "take, and every page a cheaper lane doubts. The same model reads the pictures of lane c",
                    settings=("indexer.vlm", "models.reader", "models.memory_limit_gb"),
                    env_only=("RAG_SEARCH_VLM_PAGE_TIMEOUT", "RAG_SEARCH_VLM_FREE_GB", "RAG_SEARCH_VLM_BACKEND"), where=GPU),
          )),
    Stage("3.3", "gate", "Gate", DOCUMENT, CPU,
          "deterministic checks on every page: coverage, script, tables, resolution, running balances and totals, runaway output; "
          "for a page read by OCR also the amount and plausibility of the text; for a page whose pictures the reader was to read, "
          "that it read them all",
          constants=(("min characters on a scanned page with ink", 20), ("share of a text layer that must survive", 0.5),
                     ("single-letter word share that marks OCR noise", 0.4), ("minimum resolution (dpi)", 150))),
    Stage("3.4", "repair", "Repair", DOCUMENT, GPU,
          "a table cell that breaks the arithmetic is cut out, read again and replaced only when a second, "
          "independent reader and the arithmetic agree",
          settings=("indexer.repair", "models.repair"), env_only=("RAG_SEARCH_REPAIR_SECOND",), optional=True,
          constants=(("cells repaired per page at most", 10),)),
    Stage("3.5", "reconcile", "Reconcile", DOCUMENT, CPU,
          "a table that runs across a page break is joined (the continuation gets the header) and checked across "
          "the break"),
    Stage("3.6", "photo", "Photo details", DOCUMENT, CPU,
          "a photograph (3.0 decided) is indexed from a section of facts, never read by the document reader: when it was taken (with "
          "the time zone), the GPS position, camera and size, how many faces were found (3.9 Faces), a text found in the picture of at least "
          "four letters, and a description from the cache; a photographed page goes down the lanes and gets the same section "
          "added at the end",
          optional=True, constants=(("letters of text found in a picture kept", 4),)),
    Stage("3.7", "locate", "Locate", DOCUMENT, CPU,
          "for every position (a photograph's GPS, the coordinates of a Timeline): the Overture area it is in, the GeoNames "
          "town it is near, and the Overture places within 100 m (the nearest place to eat within 150 m) as candidates with "
          "their distance; only the map data that is installed is used, nothing is downloaded here (Models tab, Maps)",
          optional=True, constants=(("places listed at most", 5), ("map cell (degrees)", 0.05))),
    Stage("3.8", "timeline", "Timeline", DOCUMENT, CPU,
          "a .json file that is a Google Maps Timeline export (phone, semanticSegments or Takeout; recognised by its "
          "content) becomes a day-by-day log: one line per visit and journey with times, geo: positions, the Google place "
          "ID as it is, and the 3.7 lines; a .json that is not one (3.0 found out, or the file proved not to be) is read as "
          "plain structured text",
          optional=True),
    Stage("3.9", "faces", "Faces", DOCUMENT, CPU,
          "a photograph's faces are found (OpenCV YuNet at two sizes, five points on each) and fingerprinted (SFace, 128 numbers) after 3.7 Locate; "
          "the count is a line of its details and each face goes to the People store (`core/faces.py`, never into the Markdown or "
          "the index), once per photograph checksum. A photograph indexed before its faces were found is looked at without being "
          "converted or embedded again, so the first run after the models are installed catches up everything. Without the "
          "models (downloaded on request: `rag-search people setup`, the People tab) the step is left out",
          optional=True, constants=(("a face the finder must be this sure of", 0.8),)),
    Stage("3.10", "describe", "Describe", DOCUMENT, GPU,
          "a photograph is described by a vision model, after 3.9 Faces and before 4 Chunk, and a video from up to three of its "
          "frames (black ones and repeats left out): a short description written into its "
          "record, marked as machine-written, so it is chunked and embedded once, complete. "
          "One process holds the model (image files are converted one after another in the run's own process, after the "
          "documents; the model is released before the embedder loads). Cached by the photograph, the model and the prompt, so "
          "a map refresh or a rebuild never repeats it. Left undescribed for now when memory is short or the model is missing: "
          "the pass after a run, and `rag-search photos describe`, catch up",
          settings=("models.describe", "models.describe_auto"), optional=True,
          constants=(("photographs of the test described without a false statement (8B)", "38 of 38"),)),
    Stage("3.11", "video", "Video details", DOCUMENT, CPU,
          "a video (3.0 decided, by its extension) is indexed from a section of facts its file records (3.10 adds what its frames "
          "show; its sound is not read): when it was taken (the phone's own date with its offset, else the movie header's UTC time), the GPS position "
          "(3.7 Locate gives it a place), camera, size and duration, read from the QuickTime / MP4 header atoms (an .avi: size and "
          "duration only). The video of a Live Photo (IMG_1234.MOV beside IMG_1234.HEIC) is left out by 1 Discover: its "
          "photograph is indexed",
          optional=True, constants=(("milliseconds to read a video's details (the frames are skipped)", "about 1"),)),
    Stage("4", "chunk", "Chunk", DOCUMENT, CPU,
          "split the Markdown into passages that never cross a page; tables and code stay whole where they fit",
          settings=("indexer.chunk_size", "indexer.chunk_overlap")),
    Stage("5", "embed", "Embed", RUN, GPU,
          "turn every new passage into a vector; the model is loaded once per run, after all documents are converted",
          settings=("models.embedding", "models.embed_batch", "models.max_seq", "models.dtype", "models.device", "models.quantize"),
          also_used_by={"models.dtype": ("S3", "S5"), "models.device": ("S3", "S5"), "models.quantize": ("S3", "S5"), "models.embedding": ("S3",),
                        "models.max_seq": ("S3",), "models.embed_batch": ("S3",)}),
    Stage("5.2", "pictures", "Picture vectors", RUN, GPU,
          "one vector per photograph from its pixels (SigLIP 2, `core/pictures.py`), after the text vectors, with the "
          "picture model loaded once; kept in pictures.npy with a key of its own, so a new picture model embeds only the "
          "photographs again and a photograph indexed before picture vectors existed is caught up without being converted "
          "or embedded again. Nothing is downloaded by a run: without the model (Models tab) the step is left out",
          settings=("models.picture",), also_used_by={"models.picture": ("S3b",)}, optional=True,
          constants=(("photographs per second, SigLIP 2 base on the Apple GPU (opening the file included)", "about 18"),)),
    Stage("6", "write", "Write", DOCUMENT, CPU,
          "nodes.json and embeddings.npy, then index.meta.json last, so a half-written document is never taken "
          "for a finished one"),
    Stage("7", "merge", "Merge", COLLECTION, CPU,
          "concatenate the documents' vectors into the collection's index for search (nothing is re-embedded)"),
    Stage("8", "publish", "Publish", COLLECTION, CPU,
          "hard-link the new generation, switch the \"current\" symlink, tell the search daemon to reload; "
          "the previous generation is kept until the search daemon has switched", settings=("indexer.auto_publish",), constants=(("generations kept", 2),)),
)

SEARCH: tuple[Stage, ...] = (
    Stage("S1", "access", "Access", QUERY, CPU, "which collections this client may search; an unknown name is "
                                                  "refused like a typo"),
    Stage("S2", "keyword", "Keyword", QUERY, CPU, "BM25 over the chunk text: exact terms, identifiers, versions; "
                                                    "the pool size below applies to both retrievers",
          settings=("search.retrieval_pool",), also_used_by={"search.retrieval_pool": ("S3",)},
          constants=(("k1", 1.5), ("b", 0.75))),
    Stage("S3", "vectors", "Vectors", QUERY, GPU, "cosine similarity of the query vector with every passage vector; the "
                                                    "models are loaded when the search daemon starts",
          settings=("search.prewarm",)),
    Stage("S3b", "picture_search", "Picture vectors", QUERY, GPU,
          "the query through the picture model's text side (\"a photo of ...\") against every photograph's picture "
          "vector: finds what a photograph shows when its description does not say it. No floor: the reranker keeps "
          "photographs out of document queries", optional=True),
    Stage("S4", "fuse", "Fuse", QUERY, CPU, "reciprocal rank fusion of the three lists (keyword, text vectors, "
                                              "picture vectors) into one pool",
          settings=("search.rrf_k", "search.stages")),
    Stage("S5", "rerank", "Rerank", QUERY, GPU, "a cross-encoder reads query and passage together and re-orders the "
                                                  "best candidates; the multimodal one (Qwen3-VL-Reranker) also looks "
                                                  "at the picture of each photograph",
          settings=("models.reranker", "search.rerank_pool", "models.rerank_batch", "models.rerank_max_len"),
          optional=True),
    Stage("S6", "top_k", "Top k", QUERY, CPU, "the best passages with page, heading, snippet and score",
          settings=("search.top_k",)),
)

ALL: tuple[Stage, ...] = INDEXING + SEARCH
BY_ID: dict[str, Stage] = {s.id: s for s in ALL}
BY_KEY: dict[str, Stage] = {s.key: s for s in ALL}

# What a change of each kind invalidates, in stage terms (the "When is a document re-indexed?" table).
FINGERPRINT_INPUTS: tuple[tuple[str, str], ...] = (
    ("the source file (SHA-256)", "3"),
    ("conversion settings: OCR mode, engine, languages, table mode, pipeline, PDF backend, routing, "
     "and the document reader or repair being switched off", "3"),
    ("chunk size, chunk overlap, chunker version, index format", "4"),
    ("the embedding model", "5"),
    ("the picture model (photographs only; nothing is converted or embedded again)", "5.2"),
)

# Settings that are `config.json` keys but not tunables of spec.py (a model choice, a switch, a limit).
MODEL_KEYS = ("models.embedding", "models.reranker", "models.picture", "models.reader", "models.repair", "models.describe", "models.describe_auto", "models.memory_limit_gb")
CONFIG_KEYS = MODEL_KEYS + ("indexer.jobs", "indexer.auto_publish", "search.prewarm")


def id_of(key: str) -> str:
    """The stage number of a stage key ("profile" -> "3.1"); the key itself when it is not a stage (never raises)."""
    st = BY_KEY.get(key)
    return st.id if st else key


def named(key: str) -> str:
    """"3.1 Profile" for a stage key; the key with underscores as spaces when it is not one."""
    st = BY_KEY.get(key)
    return f"{st.id} {st.name}" if st else key.replace("_", " ")


def indexing_ids() -> list[str]:
    return [s.id for s in INDEXING]


def children(stage_id: str) -> list[Stage]:
    return [s for s in ALL if s.parent == stage_id]


def owner_of(setting: str) -> Stage | None:
    """The stage that owns ``section.key`` (None if no stage does)."""
    for s in ALL:
        if setting in s.settings:
            return s
    return None


def owners_of(setting: str) -> list[Stage]:
    return [s for s in ALL if setting in s.settings]


def label(stage_id: str) -> str:
    s = BY_ID.get(stage_id)
    return s.title if s else stage_id


def describe() -> list[dict[str, Any]]:
    """The registry as JSON for the dashboard."""
    out = []
    for s in ALL:
        out.append({"id": s.id, "key": s.key, "name": s.name, "scope": s.scope, "where": s.where,
                    "what": s.what, "settings": list(s.settings), "env_only": list(s.env_only),
                    "also_used_by": {k: list(v) for k, v in s.also_used_by.items()},
                    "optional": s.optional, "parent": s.parent,
                    "constants": [{"label": a, "value": b} for a, b in s.constants],
                    "groups": [{"id": g.id, "name": g.name, "what": g.what, "where": g.where,
                                "settings": list(g.settings), "env_only": list(g.env_only)} for g in s.groups]})
    return out
