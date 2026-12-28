"""Dates in queries, and when a photograph was taken (core/dates.py); albums and Indian scripts in keyword search."""

import unittest
from datetime import date

import numpy as np

from rag_search.core import dates
from rag_search.core.bm25 import BM25, tokenize
from rag_search.core.search import IndexData

TODAY = date(2026, 12, 28)


def media(name: str, folder: str = "x") -> dict:
    return {"source_name": name, "doc_path": f"{folder}/{name.rsplit('.', 1)[0]}", "src_path": f"/s/{folder}/{name}"}


class UnderstandTests(unittest.TestCase):
    def ask(self, q):
        return dates.understand(q, TODAY)

    def test_the_days_a_date_covers(self):
        for q, want in {
            "photos from March 2024": [(20240301, 20240331)],
            "photos 2024-02": [(20240201, 20240229)],
            "sept 2020 trek": [(20200901, 20200930)],
            "14th of March 2024": [(20240314, 20240314)],
            "March 14, 2024": [(20240314, 20240314)],
            "2024-03-14": [(20240314, 20240314)],
            "in 2023": [(20230101, 20231231)],
            "between 2020 and 2022": [(20200101, 20221231)],
            "from March 2020 to May 2021": [(20200301, 20210531)],
            "2021 and 2023": [(20210101, 20211231), (20230101, 20231231)],
            "since 2020": [(20200101, 99999999)],
            "last month": [(20261101, 20261130)],
            "last year": [(20250101, 20251231)],
            "yesterday": [(20261227, 20261227)],
        }.items():
            with self.subTest(q):
                self.assertEqual(self.ask(q).spans, want)
        before, after = self.ask("before 2010").spans[0], self.ask("after 2010").spans[0]
        self.assertTrue(before[0] <= 20091231 <= before[1] < 20100101)
        self.assertTrue(20101231 < after[0] <= 20110101)

    def test_what_is_not_a_date(self):
        for q in ("golden gate", "you may open it", "photos on port 2049", "version 9.2020.1", "v2024 notes", "31 February 2024",
                  "file-2023-a", ""):
            with self.subTest(q):
                self.assertIsNone(self.ask(q))

    def test_the_rest_of_the_query_and_what_it_asks_for(self):
        a = self.ask("tiger photos taken in March 2024")
        self.assertEqual((a.rest, a.media, a.fine), ("tiger photos", True, True))
        self.assertEqual(self.ask("show me all my photos from 2019").rest, "")
        self.assertFalse(self.ask("2024 annual report").media)
        self.assertFalse(self.ask("container image from 2024").media)      # a word for something else among documents
        self.assertEqual(self.ask("videos from 2019").kinds, dates.VIDEO_EXTENSIONS)


class TakenTests(unittest.TestCase):
    def test_the_taken_line_then_the_file_name_then_the_folder(self):
        self.assertEqual(dates.taken_of("- Taken: 2024-03-14 10:00:00", media("IMG_20200101_1.jpg", "Goa 2019")), (20240314, 20240314))
        self.assertEqual(dates.taken_of("", media("IMG_20200102_101010.jpg", "Goa 2019")), (20200102, 20200102))
        self.assertEqual(dates.taken_of("", media("DSC_2010.jpg", "Goa 2019")), (20190101, 20191231))   # a counter, not a year
        self.assertEqual(dates.taken_of("", media("a.jpg", "Goa_Dec_2015")), (20151201, 20151231))
        self.assertIsNone(dates.taken_of("", media("a.jpg", "2009-2011")))
        self.assertIsNone(dates.taken_of("", media("a.jpg", "Goa")))


class KeywordTests(unittest.TestCase):
    def test_words_of_indian_scripts_stay_whole(self):
        self.assertEqual(tokenize("मुंबई किल्ला"), ["मुंबई", "किल्ला"])
        self.assertEqual(tokenize("தமிழ்நாடு"), ["தமிழ்நாடு"])
        self.assertEqual(tokenize("क\u094d\u200dष"), tokenize("क\u094dष"))

    def test_an_accent_is_the_same_letter_however_it_is_written(self):
        self.assertEqual(tokenize("Cafe\u0301"), tokenize("Caf\u00e9"))

    def test_compound_words_are_cut_as_before(self):
        self.assertEqual(tokenize("svm-name 9.16.1"), ["svm-name", "svm", "name", "9.16.1", "9", "16", "1"])

    def test_the_album_and_the_month_are_read_with_the_photograph_only(self):
        nodes = [{"id": "1", "text": "- Taken: 2024-03-14 10:00:00", "metadata": media("a.jpg", "Trips/Hampi_ruins")},
                 {"id": "2", "text": "more of it", "metadata": media("a.jpg", "Trips/Hampi_ruins")},
                 {"id": "3", "text": "- Taken: 2024-03-14", "metadata": media("a.md", "Trips")}]
        d = IndexData(nodes, np.zeros((3, 4), dtype=np.float32), BM25([]))
        self.assertEqual(d.about, {0: "- Album: Trips / Hampi ruins\n- Month: March (Mar) 2024"})
        self.assertEqual(d.taken, {"/s/Trips/Hampi_ruins/a.jpg": (20240314, 20240314)})
        self.assertIn("Hampi ruins", d.rerank_text(0, False))
        self.assertEqual(d.rerank_text(2, False), "- Taken: 2024-03-14")


if __name__ == "__main__":
    unittest.main()
