from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agent.tools import ToolRegistry


class ToolRegistryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.workspace = Path(self.temp_dir.name)
        self.registry = ToolRegistry(self.workspace)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_write_then_read_file(self) -> None:
        self.registry.call(
            "write_workspace_file",
            {"path": "notes/hello.txt", "content": "hello from the agent"},
        )

        payload = json.loads(self.registry.call("read_workspace_file", {"path": "notes/hello.txt"}))
        self.assertEqual(payload["content"], "hello from the agent")

    def test_prevents_path_escape(self) -> None:
        with self.assertRaises(ValueError):
            self.registry.call("read_workspace_file", {"path": "../secret.txt"})

    def test_lists_workspace_entries(self) -> None:
        (self.workspace / "docs").mkdir()
        (self.workspace / "README.md").write_text("demo", encoding="utf-8")

        payload = json.loads(self.registry.call("list_workspace_files", {}))
        paths = {entry["path"] for entry in payload["entries"]}
        self.assertEqual(paths, {"README.md", "docs"})


if __name__ == "__main__":
    unittest.main()
