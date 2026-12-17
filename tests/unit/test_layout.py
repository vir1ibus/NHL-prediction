import gzip
import json
import subprocess
import sys
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "engine")]


from app.backend.assembly import restored
from ice_engine.core.files import input_hash, input_path, read_json
from ice_engine.forecast.runtime.cli import installed_runtime
from ice_engine.forecast.runtime.registry import Sources
from ice_engine.forecast.runtime.service import Serving
from ice_engine.ratings import NEUTRAL_SITES, SEED, read_seed
from ice_engine.release_integrity import archived_identity
from services import outcome_policy
from services import pregame
from services import releases as selection
from services.releases import tilt_score
from services.match_centre import archive_summary


class LayoutTests(unittest.TestCase):
    def test_streamlit_imports(self):
        command = """import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd() / 'interface'))
from ice_edge.about import model_overview
from app.backend import database
assert database.FILE.as_posix() == 'data/database/forecasts.sqlite'
"""
        status = subprocess.run([sys.executable, "-B", "-c", command], cwd=ROOT / "app",
                                capture_output=True, timeout=60, encoding="utf-8", errors="replace")
        self.assertEqual(status.returncode, 0, status.stderr[-1800:])

    def test_rating_files_for_new_games(self):
        self.assertTrue(read_json(ROOT / NEUTRAL_SITES))
        self.assertTrue(next(iter(read_seed(ROOT / SEED))))

    def test_compressed_inputs(self):
        for folder in ("sources", "historical_inputs"):
            with self.subTest(folder=folder), TemporaryDirectory(dir=ROOT) as base:
                root = Path(base)
                raw = b'{"season":2026}'
                key = sha256(raw).hexdigest()
                path = root / pregame.WORK / folder / (key + ".json")
                path.parent.mkdir(parents=True)
                packed = path.with_suffix(".json.gz")
                packed.write_bytes(gzip.compress(raw))
                reference = {"file": path.relative_to(root).as_posix(), "sha256": key}
                sources = Sources(root)
                self.assertEqual(sources.address(reference)[0], packed)
                self.assertEqual(input_hash(input_path(path)), key)
                self.assertEqual(read_json(packed), {"season": 2026})
                self.assertEqual(pregame.stored(root, folder, {"season": 2026}), reference)
                self.assertFalse(path.exists())
                meta = {"calculation_recipe": reference, "input_verified": True}
                selection._check_recipe(root, meta)
                packed.write_bytes(gzip.compress(b"{}"))
                with self.assertRaisesRegex(ValueError, "PACKET_CHANGED"):
                    selection._check_recipe(root, meta)

    def test_primary_and_goalie_weights(self):
        policy = outcome_policy.load_policy(ROOT)
        self.assertEqual(policy.alpha, 0)
        self.assertTrue(policy.quality_sha256)
        score = [[.2, .2], [.4, .2]]
        self.assertEqual(tilt_score(score, policy.alpha, .4).alpha, 0)
        self.assertEqual(tilt_score(score, .75, .4).alpha, .75)

    @unittest.skipUnless((ROOT / "data/forecasts/personal/index.json").exists(), "Нужны архивные карточки")
    def test_archived_version(self):
        service = Serving(ROOT, installed_runtime(ROOT)[1])
        game_id = "2024020965"
        game = service.calendar[game_id]
        key, _ = read_json(ROOT / "data/forecasts/personal/index.json")[game_id]
        card, _ = service.card(game, "PERSONAL", None, key, None)
        bank = service.index["banks"][game["personal_partition"]]["sha256"]
        result = archive_summary(card, bank, policy=archived_identity(ROOT)["policy"])
        self.assertEqual(result, json.loads(restored(ROOT, "personal", game_id, key))["summary"])
