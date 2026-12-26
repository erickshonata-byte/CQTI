"""The checker of the daily market notes. All notes here are SYNTHETIC."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("check_notes", ROOT / ".claude" / "skills" / "market-notes" / "check_notes.py")
cn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cn)


def run(analyst, desk=None, names=None):
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "2030-01-02"
        p.mkdir()
        (p / "analyst.yaml").write_text(yaml.safe_dump(analyst), encoding="utf-8")
        (p / "desk.yaml").write_text(yaml.safe_dump(desk or {"questions": []}), encoding="utf-8")
        return cn.check("2030-01-02", Path(t), names)


GOOD = {"headline": "SYNTHETIC", "summary": "Up {spx_d1|1}% [1].", "sources": {1: ["A", "https://example.com", "official"]},
        "events": [{"time": "2030-01-03 20:30", "name": "x", "source": "A [1]"}]}


class TestCheckNotes(unittest.TestCase):
    def test_good_notes_pass(self):
        self.assertEqual(run(GOOD, {"catalysts": [{"when": "No date"}, {"date": "2030-01-05"}]}), ([], []))

    def test_each_mistake_is_an_error(self):
        for bad in ({"summary": "Up {spx_d1}%"}, {"summary": "Up [7]"}, {"sources": {}}, {"sources": {1: ["A"]}},
                    {"events": [{"time": "2030-01-01 20:30", "name": "x", "source": "A"}]},
                    {"events": [{"name": "x", "source": "A"}]}, {"events": [{"time": "2030-01-03 20:30", "name": "x"}]}):
            self.assertTrue(run(GOOD | bad)[0], bad)
        self.assertTrue(run(GOOD, {"catalysts": [{"date": "2030-01-01"}]})[0])
        self.assertTrue(run(GOOD, {"catalysts": [{"title": "x"}]})[0])

    def test_a_desk_number_in_the_main_notes_is_an_error(self):
        self.assertEqual(run(GOOD, names={"spx_d1"})[0], [])
        self.assertIn("br200", run(GOOD | {"headline": "{br200|0}%"}, names={"spx_d1"})[0][0])

    def test_missing_desk_numbers_are_all_named(self):
        from unittest import mock
        from cqti.intelligence import desk_build
        with tempfile.TemporaryDirectory() as t, mock.patch.object(desk_build, "note_values", return_value={"a": 1.0}):
            p = Path(t) / "2030-01-02"
            p.mkdir()
            (p / "desk.yaml").write_text('x: "{a|0} {b|1}"\ny: "{c|0}"', encoding="utf-8")
            with self.assertRaisesRegex(KeyError, "b, c"):
                desk_build.notes("2030-01-02", {}, {}, Path(t))
            (p / "desk.yaml").write_text('# {name|1} explains the format\nx: "{a|0}"', encoding="utf-8")
            self.assertEqual(desk_build.notes("2030-01-02", {}, {}, Path(t)), {"x": "1"})

    def test_typed_number_without_source_is_a_warning(self):
        self.assertTrue(any("typed percentage" in w for w in run(GOOD | {"headline": "Up 5% today"})[1]))


if __name__ == "__main__":
    unittest.main()
