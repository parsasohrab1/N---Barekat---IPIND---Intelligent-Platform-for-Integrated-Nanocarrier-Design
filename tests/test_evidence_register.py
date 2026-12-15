import json
import tempfile
import unittest
from pathlib import Path

from tools.check_evidence import validate


class EvidenceRegisterTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "report.txt").write_text("Report")
        self.entry = {
            "id": "example",
            "kind": "synthetic",
            "status": "reported",
            "source": "report.txt",
            "scope": "Example report",
        }

    def test_valid(self):
        self.assertEqual(validate([self.entry], self.root), [])

    def test_duplicate_ids(self):
        self.assertTrue(validate([self.entry, self.entry], self.root))

    def test_invalid_source(self):
        for source in ("../outside", "/etc/passwd", "missing.txt", None):
            with self.subTest(source=source):
                self.assertTrue(validate([{**self.entry, "source": source}], self.root))

    def test_independent_status_requires_report(self):
        entry = {**self.entry, "status": "independently_verified"}
        self.assertTrue(validate([entry], self.root))
        (self.root / "review.txt").write_text("Independent review")
        entry.update(verification_source="review.txt", reviewer="Reviewer", review_date="2026-01-01")
        self.assertEqual(validate([entry], self.root), [])

    def test_malformed_entries(self):
        for entries in (None, [], [None], [{**self.entry, "kind": []}]):
            with self.subTest(entries=entries):
                self.assertTrue(validate(entries, self.root))

    def test_repository_register(self):
        root = Path(__file__).resolve().parents[1]
        entries = json.loads((root / "docs/evidence_register.json").read_text())
        self.assertEqual(validate(entries, root), [])


if __name__ == "__main__":
    unittest.main()
