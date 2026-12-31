import json
import unittest
from pathlib import Path

from runtime.events.ir import load_jsonl

try:
    import jsonschema
except ImportError:  # pragma: no cover
    jsonschema = None

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(jsonschema is not None, "jsonschema 未安装")
class TestSchema(unittest.TestCase):
    def test_seed_matches_json_schema(self):
        schema = json.loads(
            (ROOT / "schema" / "events" / "v0.1" / "episode.schema.json").read_text(encoding="utf-8")
        )
        validator = jsonschema.Draft7Validator(schema)
        eps = load_jsonl(ROOT / "data" / "seed" / "episodes.jsonl")
        for ep in eps:
            errors = sorted(validator.iter_errors(ep), key=str)
            self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
