"""Videos: 3.11 Video details from the QuickTime / MP4 header atoms, and the Live Photo videos 1 Discover leaves out."""

from __future__ import annotations

import json
import struct
from datetime import UTC, datetime
from pathlib import Path
from unittest import mock

from rag_search import locations, reference
from rag_search.core import describe, indexer, understanding, video
from rag_search.core.conversion import runview
from tests.helpers import FakeEmbedder, TempHome
from tests.portable.test_photo import fake_fetch, jpeg


def atom(kind: bytes, body: bytes) -> bytes:
    return struct.pack(">I4s", 8 + len(body), kind) + body


def quicktime(path: Path, *, keys: dict[str, str] | None = None, udta: dict[bytes, str] | None = None,
              created: int = 0, seconds: float = 32.0, size=(1920, 1080), rotated=False) -> Path:
    """A minimal QuickTime file: a movie header, one video track header, Apple's keys / ilst metadata, and a few bytes of
    frames."""
    mvhd = atom(b"mvhd", bytes(4) + struct.pack(">IIII", created, created, 600, int(seconds * 600)) + bytes(80))
    matrix = (0, 65536, 0, -65536, 0, 0, 0, 0, 1 << 30) if rotated else (65536, 0, 0, 0, 65536, 0, 0, 0, 1 << 30)
    tkhd = atom(b"tkhd", bytes(4) + struct.pack(">IIII", 0, 0, 1, 0) + struct.pack(">I", 0) + bytes(8)
                + struct.pack(">hhhh", 0, 0, 0, 0) + struct.pack(">9i", *matrix)
                + struct.pack(">II", size[0] << 16, size[1] << 16))
    parts = [mvhd, atom(b"trak", tkhd)]
    if keys:
        names = list(keys)
        kbody = struct.pack(">II", 0, len(names)) + b"".join(
            struct.pack(">I4s", 8 + len(n), b"mdta") + n.encode() for n in names)
        items = b"".join(atom(struct.pack(">I", i + 1), atom(b"data", struct.pack(">II", 1, 0) + keys[n].encode()))
                         for i, n in enumerate(names))
        parts.append(atom(b"meta", atom(b"hdlr", bytes(24)) + atom(b"keys", kbody) + atom(b"ilst", items)))
    if udta:
        parts.append(atom(b"udta", b"".join(atom(k, struct.pack(">HH", len(v.encode()), 0) + v.encode())
                                            for k, v in udta.items())))
    path.write_bytes(atom(b"ftyp", b"qt  \x00\x00\x00\x00qt  ") + atom(b"mdat", b"\x00" * 64) + atom(b"moov", b"".join(parts)))
    return path


IPHONE = {"com.apple.quicktime.creationdate": "2024-03-14T13:12:05+0530",
          "com.apple.quicktime.location.ISO6709": "+19.0905+078.3412+312.000/",
          "com.apple.quicktime.make": "Apple", "com.apple.quicktime.model": "iPhone 13 Pro"}


class VideoDetailsTests(TempHome):
    def test_an_iphone_video_has_its_local_time_position_camera_size_and_duration(self):
        meta = video.read_meta(quicktime(self.tmp / "IMG_1.MOV", keys=IPHONE, seconds=64.0, rotated=True))
        self.assertEqual(str(meta["when"]), "2024-03-14 13:12:05")
        self.assertEqual(meta["offset"], "+05:30")
        self.assertAlmostEqual(meta["lat"], 19.0905)
        self.assertAlmostEqual(meta["lon"], 78.3412)
        self.assertEqual(meta["altitude"], 312.0)
        self.assertEqual(meta["camera"], "Apple iPhone 13 Pro")
        self.assertEqual(meta["size"], (1080, 1920))          # held upright: shown as it was filmed
        self.assertEqual(meta["duration"], 64.0)

    def test_an_mp4_without_metadata_has_the_movie_header_time_in_utc(self):
        utc = UTC
        created = int((datetime(2020, 12, 22, 1, tzinfo=utc) - datetime(1904, 1, 1, tzinfo=utc)).total_seconds())
        meta = video.read_meta(quicktime(self.tmp / "a.mp4", created=created))
        self.assertEqual(str(meta["when"]), "2020-12-22 01:00:00")
        self.assertEqual(meta["offset"], "+00:00")
        self.assertNotIn("lat", meta)

    def test_an_android_position_in_udta(self):
        meta = video.read_meta(quicktime(self.tmp / "b.mp4", udta={b"\xa9xyz": "-33.8688+151.2093/"}))
        self.assertAlmostEqual(meta["lat"], -33.8688)
        self.assertAlmostEqual(meta["lon"], 151.2093)

    def test_a_file_that_is_not_a_video_has_no_details(self):
        (self.tmp / "x.mov").write_bytes(b"not a movie at all")
        self.assertEqual(video.read_meta(self.tmp / "x.mov"), {})
        self.assertEqual(video.block(self.tmp / "x.mov", self.paths), "")

    def test_the_section_uses_the_photograph_labels(self):
        text = video.block(quicktime(self.tmp / "IMG_2.MOV", keys=IPHONE, seconds=3725), self.paths)
        self.assertTrue(text.startswith("## Video details\n\n- Taken: 2024-03-14 13:12:05 +05:30 (Thursday)"))
        self.assertIn("- Position: 19.09050 N, 78.34120 E, altitude 312 m (geo:19.09050,78.34120)", text)
        self.assertIn("- Camera: Apple iPhone 13 Pro", text)
        self.assertIn("- Duration: 1 h 2 min", text)

    def test_durations_read_naturally(self):
        self.assertEqual([video.duration_text(s) for s in (0.4, 2.9, 59, 64, 3725)], ["1 s", "3 s", "59 s", "1 min 4 s", "1 h 2 min"])

    def test_a_live_photo_video_belongs_to_its_picture(self):
        names = ["IMG_7.HEIC", "IMG_7.MOV", "IMG_8.MOV", "clip.mp4", "clip.txt"]
        self.assertEqual(video.companion_of(Path("IMG_7.MOV"), names), "IMG_7.HEIC")
        self.assertEqual(video.companion_of(Path("IMG_8.MOV"), names), "")
        self.assertEqual(video.companion_of(Path("clip.mp4"), names), "")      # a text file is not a picture

    def test_understood_as_a_video(self):
        text = video.block(quicktime(self.tmp / "IMG_3.MOV", keys=IPHONE), self.paths)
        u = understanding.of_document(fmt="video", suffix=".mov", status="prepared", text=text, route="video")
        self.assertEqual((u["kind"], u["track"]), ("video", "video"))
        self.assertEqual(u["missing"], ["place"])                # no map data installed in this test
        bare = video.block(quicktime(self.tmp / "c.mp4"), self.paths)
        u = understanding.of_document(fmt="video", suffix=".mp4", status="prepared", text=bare, route="video")
        self.assertEqual((u["grade"], u["missing"]), ("partial", ["time", "position"]))
        self.assertEqual(runview._format_of("x/IMG_3.MOV"), "video")


class IndexedVideoTests(TempHome):
    def setUp(self):
        super().setUp()
        self.use_fake_backends()
        reference.download(self.paths, "geonames", fetch=fake_fetch)

    def test_a_video_is_indexed_from_its_details_and_a_live_photo_video_is_left_out(self):
        (self.sdir / "trip").mkdir()
        quicktime(self.sdir / "trip" / "IMG_9.MOV", keys=IPHONE)
        jpeg(self.sdir / "trip" / "IMG_10.jpg")
        quicktime(self.sdir / "trip" / "IMG_10.MOV", keys=IPHONE, seconds=2.9)
        with mock.patch("rag_search.core.docling_convert.convert_file", side_effect=AssertionError("docling")):
            found, unsup = locations.scan_tree(self.sdir, indexer.exclude_dirs(self.paths))
            summary = indexer.run_index(self.paths, found, self.roots(), unsupported=unsup, jobs=1, embedder=FakeEmbedder(),
                                        progress=lambda e: None)
        text = next(self.paths.markup.rglob("IMG_9.md")).read_text(encoding="utf-8")
        self.assertTrue(text.startswith("<!-- page 1 -->\n\n## Video details"))
        self.assertIn("Town: at Nirmal, Telangana, India", text)
        nodes = json.loads(next(self.paths.index.rglob("IMG_9/nodes.json")).read_text())["nodes"]
        self.assertTrue(any("2024-03-14" in n["text"] for n in nodes))
        meta = json.loads(next(self.paths.index.rglob("IMG_9/index.meta.json")).read_text())
        self.assertEqual(meta["conversion"]["branches"], {"video": 1})
        self.assertEqual([u["companion"] for u in summary["live_photo"]], ["IMG_10.jpg"])
        self.assertEqual(summary["unsupported_extension"], [])
        self.assertFalse(any(e["src"].endswith("IMG_10.MOV") for e in summary["errors"]))   # not "the same name as"
        self.assertEqual(summary["indexed"], 2)                                               # the video and the photo

    def test_an_unchanged_video_keeps_its_kind_and_grade_and_is_skipped_from_its_record(self):
        (self.sdir / "clips").mkdir()
        quicktime(self.sdir / "clips" / "IMG_11.MOV", keys=IPHONE)
        found, unsup = locations.scan_tree(self.sdir, indexer.exclude_dirs(self.paths))
        indexer.run_index(self.paths, found, self.roots(), unsupported=unsup, jobs=1, embedder=FakeEmbedder(),
                          progress=lambda e: None)
        events: list[dict] = []
        log = self.tmp / "stages.jsonl"
        indexer.run_index(self.paths, found, self.roots(), unsupported=unsup, jobs=1, embedder=FakeEmbedder(),
                          progress=events.append, stage_log=log)
        docs = [e["doc"] for e in events if "doc" in e]
        self.assertEqual([(d["status"], d["understood"]["kind"]) for d in docs], [("skipped", "video")])
        # skipped from its record alone (no file read, no conversion process): its doc event says so, and the run view
        # counts it as a file 3.0 Sniff sorted as unchanged
        self.assertEqual((docs[0].get("fast"), docs[0].get("route")), (True, "video"))
        from rag_search.core.conversion import runview
        st = runview._fresh()
        runview._feed(st, json.dumps({"ts": 1.0, "event": "doc", **docs[0]}))
        self.assertEqual(st["steps"]["sniff"]["routes"], {"unchanged": 1})
        self.assertEqual(st["unchanged_done"], 1)


def film(path: Path, shades: list[int], per: int = 10) -> Path:
    """A real little video (needs OpenCV): *per* frames of each shade, with a pattern on the ones that are not black."""
    import cv2
    import numpy as np

    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
    for shade in shades:
        im = np.full((240, 320, 3), shade, np.uint8)
        for _ in range(per):
            out.write(im)
    out.release()
    return path


class FrameTests(TempHome):
    def setUp(self):
        super().setUp()
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.skipTest("needs OpenCV")

    def test_three_frames_with_their_times_at_most_the_asked_size(self):
        got, why = video.frames(film(self.tmp / "a.mp4", [60, 140, 220]), self.tmp, 160)
        self.assertEqual(([round(at, 1) for at, _p in got], why), ([0.6, 1.5, 2.4], ""))
        from PIL import Image
        with Image.open(got[0][1]) as im:
            self.assertEqual(im.size, (160, 120))

    def test_black_frames_and_repeats_are_left_out(self):
        got, _why = video.frames(film(self.tmp / "b.mp4", [0, 140, 140]), self.tmp, 160)
        self.assertEqual([round(at, 1) for at, _p in got], [1.5])
        self.assertEqual(video.frames(film(self.tmp / "c.mp4", [0]), self.tmp, 160), ([], "the frames of the video are black"))

    def test_a_file_without_frames_says_so(self):
        got, why = video.frames(quicktime(self.tmp / "d.mov"), self.tmp, 160)
        self.assertEqual((got, why), ([], "no frame of the video could be read"))


class DescribedVideoTests(TempHome):
    """3.10 for a video: a sentence per frame, in its details; an unchanged one is caught up; a black one is not tried again."""

    def setUp(self):
        super().setUp()
        self.use_fake_backends()
        from tests.portable.test_describe import StandIn
        self.model = StandIn()
        (self.sdir / "clips").mkdir()
        quicktime(self.sdir / "clips" / "IMG_11.MOV", keys=IPHONE)
        self.shots = 2

        def frames(src, out, long_side):
            got = []
            for i in range(self.shots):
                p = Path(out) / f"{i}.png"
                p.write_bytes(b"x")
                got.append((13.0 + 60 * i, p))
            return got, "" if got else "the frames of the video are black"
        for patch in (mock.patch.object(video, "frames", side_effect=frames),):
            self.frames = patch.start()
            self.addCleanup(patch.stop)
        self.addCleanup(setattr, describe, "_SHARED", None)

    def index(self, ready=True, jobs=1, **kw):
        describe._SHARED = self.model
        found, unsup = locations.scan_tree(self.sdir, indexer.exclude_dirs(self.paths))
        with mock.patch.object(describe, "inline_ready", return_value="" if ready else "off"):
            return indexer.run_index(self.paths, found, self.roots(), unsupported=unsup, jobs=jobs, embedder=FakeEmbedder(),
                                     progress=lambda e: None, **kw)

    def text(self, name="IMG_11"):
        return next(self.paths.markup.rglob(name + ".md")).read_text(encoding="utf-8")

    def test_a_new_video_is_described_from_its_frames_and_searchable(self):
        replies = iter(["Description: a dog runs on a beach\nTags: dog, beach\nPeople: 0",
                        "Description: Two people throw a ball.\nTags: beach, ball\nPeople: 2"])
        self.model.read = lambda *a, **k: {"md": next(replies)}
        self.assertEqual(self.index()["describe"]["made"], 1)
        text = self.text()
        self.assertIn("- Looks like (model-written): At 0:13: A dog runs on a beach. At 1:13: Two people throw a ball.\n", text)
        self.assertIn("- Things seen (model-written): dog, beach, ball\n", text)
        self.assertIn("- People in the picture (model count): 2\n", text)
        self.assertIn("- Duration:", text)
        nodes = json.loads(next(self.paths.index.rglob("IMG_11/nodes.json")).read_text())["nodes"]
        self.assertTrue(any("throw a ball" in n["text"] for n in nodes))

    def test_a_video_indexed_before_is_caught_up_once(self):
        self.index(ready=False)
        self.assertNotIn("Looks like", self.text())
        self.assertEqual(self.index()["describe"]["made"], 1)
        self.assertEqual(self.text().count("Described by:"), 1)
        asked = self.model.calls
        s = self.index()
        self.assertEqual((s["skipped_fresh"], s["indexed"], self.model.calls), (1, 0, asked))
        from rag_search.core import coverage
        step = coverage.report(self.paths)["total"]["steps"]["described"]
        self.assertEqual((step["done"], step["expected"]), (1, 1))
        self.index(rebuild=True, force_md=True)                      # from the cache
        self.assertEqual(self.model.calls, asked)
        self.assertIn("Looks like", self.text())

    def test_a_black_video_is_indexed_and_not_tried_again(self):
        self.shots = 0
        s = self.index()
        self.assertEqual((s["indexed"], s["describe"]["made"], self.model.calls), (1, 0, 0))
        self.assertIn("- Duration:", self.text())
        s = self.index()
        self.assertEqual((s["skipped_fresh"], s["describe"]["deferred"], self.frames.call_count), (1, 0, 1))

    def test_a_video_counts_for_its_frames_in_the_quota(self):
        quicktime(self.sdir / "clips" / "IMG_12.MOV", keys=IPHONE, seconds=9)
        quicktime(self.sdir / "clips" / "IMG_13.MOV", keys=IPHONE, seconds=10)
        self.index(ready=False)
        self.assertEqual(self.index(describe_limit=4)["describe"], {"made": 2, "deferred": 1})
        self.assertEqual(self.index(describe_limit=4)["describe"], {"made": 1, "deferred": 0})

    def test_with_a_pool_the_videos_are_described_in_this_process(self):
        quicktime(self.sdir / "clips" / "IMG_12.MOV", keys=IPHONE, seconds=9)
        jpeg(self.sdir / "clips" / "P_1.jpg")
        (self.sdir / "clips" / "a.txt").write_text("a plain text about nothing much", encoding="utf-8")
        s = self.index(jobs=2)
        self.assertEqual((s["indexed"], len(s["errors"])), (4, 0))
        self.assertIn("Looks like", self.text())
        self.assertIn("Looks like", self.text("IMG_12"))
        task = {"src": "a.mov", "route": "video"}
        self.assertEqual(indexer.by_kind([task]), ([task], []))      # nothing to describe with: the pool takes it


class SummaryTests(TempHome):
    def test_the_run_view_counts_every_unsupported_file_by_extension(self):
        from rag_search import jobs

        uns = [{"src": f"/x/{i}.db", "extension": ".db"} for i in range(30)] + [{"src": "/x/a", "extension": ""}]
        live = [{"src": "/x/IMG_1.MOV", "extension": ".mov", "companion": "IMG_1.HEIC"}]
        v = jobs.view({"id": "j", "status": "succeeded", "summary": {"unsupported_extension": uns, "live_photo": live}})
        s = v["summary"]
        self.assertEqual((s["unsupported_count"], len(s["unsupported_extension"])), (31, 20))
        self.assertEqual(s["unsupported_by_extension"], {".db": 30, "": 1})
        self.assertEqual(s["live_photo_count"], 1)
