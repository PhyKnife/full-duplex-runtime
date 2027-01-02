import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / ".cache" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tools.p7_cleanup_sessions import apply_cleanup, plan_cleanup  # noqa: E402


def _make_session(root: Path, sid: str, *, age_days: float, n_files: int = 2) -> Path:
    d = root / sid
    d.mkdir(parents=True)
    for i in range(n_files):
        (d / ("f%d.txt" % i)).write_text("x" * 10)
    old = 1_700_000_000.0 - age_days * 86400.0
    os.utime(d, (old, old))
    return d


class TestP7CleanupSessions(unittest.TestCase):
    def test_dry_run_plan_does_not_delete(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_session(root, "old-session", age_days=30)
            _make_session(root, "new-session", age_days=1)
            now = 1_700_000_000.0
            plan = plan_cleanup(root, older_than_days=14, now=now)
            self.assertEqual([p["session_id"] for p in plan], ["old-session"])
            self.assertTrue((root / "old-session").exists(), "plan 不应删除文件")

    def test_apply_deletes_only_old_sessions(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_session(root, "old-session", age_days=30)
            _make_session(root, "new-session", age_days=1)
            now = 1_700_000_000.0
            plan = plan_cleanup(root, older_than_days=14, now=now)
            result = apply_cleanup(root, plan)
            self.assertEqual(result["deleted"], ["old-session"])
            self.assertFalse((root / "old-session").exists())
            self.assertTrue((root / "new-session").exists())

    def test_session_selection_and_traversal_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "sessions"
            root.mkdir()
            outside = Path(td) / "outside"
            outside.mkdir()
            (outside / "keep.txt").write_text("keep")
            _make_session(root, "s1", age_days=1)
            plan = plan_cleanup(root, sessions=["s1"])
            self.assertEqual([p["session_id"] for p in plan], ["s1"])
            for bad in ("../outside", "a/b", "..", ""):
                with self.assertRaises(ValueError):
                    plan_cleanup(root, sessions=[bad])
            # 拒绝把 root 之外路径交给 apply
            result = apply_cleanup(root, [{"session_id": "outside", "path": str(outside)}])
            self.assertEqual(result["deleted"], [])
            self.assertTrue((outside / "keep.txt").exists())

    def test_apply_cleanup_refuses_symlink_session(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "sessions"
            root.mkdir()
            target = Path(td) / "target"
            target.mkdir()
            (target / "keep.txt").write_text("keep")
            link = root / "link-session"
            link.symlink_to(target, target_is_directory=True)
            # plan 不会选中符号链接目录；手工构造 plan 也应被 apply 拒绝
            result = apply_cleanup(root, [{"session_id": "link-session", "path": str(link)}])
            self.assertEqual(result["deleted"], [])
            self.assertTrue((target / "keep.txt").exists())


if __name__ == "__main__":
    unittest.main()
