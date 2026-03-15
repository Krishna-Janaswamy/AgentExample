from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable


ToolHandler = Callable[[dict[str, Any]], str]


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler

    def to_openai_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
            "strict": True,
        }

    def to_chat_completion_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    def __init__(self, workspace_root: Path) -> None:
        self.workspace_root = workspace_root.resolve()
        self._definitions = self._build_definitions()

    @property
    def definitions(self) -> list[ToolDefinition]:
        return list(self._definitions.values())

    def schema(self) -> list[dict[str, Any]]:
        return [tool.to_openai_tool() for tool in self.definitions]

    def chat_completion_schema(self) -> list[dict[str, Any]]:
        return [tool.to_chat_completion_tool() for tool in self.definitions]

    def call(self, name: str, arguments: dict[str, Any]) -> str:
        if name not in self._definitions:
            raise ValueError(f"Unknown tool: {name}")
        return self._definitions[name].handler(arguments)

    def _build_definitions(self) -> dict[str, ToolDefinition]:
        return {
            "get_current_time": ToolDefinition(
                name="get_current_time",
                description="Get the current local date and time.",
                parameters={
                    "type": "object",
                    "properties": {},
                    "additionalProperties": False,
                    "required": [],
                },
                handler=self._get_current_time,
            ),
            "list_workspace_files": ToolDefinition(
                name="list_workspace_files",
                description="List files and directories inside the current workspace.",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": ["string", "null"],
                            "description": "Relative path to inspect inside the workspace, or null for the workspace root.",
                        }
                    },
                    "additionalProperties": False,
                    "required": ["path"],
                },
                handler=self._list_workspace_files,
            ),
            "read_workspace_file": ToolDefinition(
                name="read_workspace_file",
                description="Read a UTF-8 text file from the current workspace.",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Relative path to the file inside the workspace.",
                        }
                    },
                    "additionalProperties": False,
                    "required": ["path"],
                },
                handler=self._read_workspace_file,
            ),
            "write_workspace_file": ToolDefinition(
                name="write_workspace_file",
                description="Create or overwrite a UTF-8 text file inside the current workspace.",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Relative path to the file inside the workspace.",
                        },
                        "content": {
                            "type": "string",
                            "description": "The full file contents to write.",
                        },
                    },
                    "additionalProperties": False,
                    "required": ["path", "content"],
                },
                handler=self._write_workspace_file,
            ),
        }

    def _resolve_workspace_path(self, relative_path: str | None) -> Path:
        target = (self.workspace_root / (relative_path or ".")).resolve()
        try:
            target.relative_to(self.workspace_root)
        except ValueError as exc:
            raise ValueError("Path must stay inside the workspace.") from exc
        return target

    def _get_current_time(self, _: dict[str, Any]) -> str:
        return json.dumps({"current_time": datetime.now().isoformat(timespec="seconds")})

    def _list_workspace_files(self, arguments: dict[str, Any]) -> str:
        target = self._resolve_workspace_path(arguments.get("path"))
        if not target.exists():
            raise ValueError(f"Path does not exist: {target.relative_to(self.workspace_root)}")
        if target.is_file():
            entries = [
                {
                    "path": str(target.relative_to(self.workspace_root)),
                    "type": "file",
                }
            ]
        else:
            entries = [
                {
                    "path": str(entry.relative_to(self.workspace_root)),
                    "type": "directory" if entry.is_dir() else "file",
                }
                for entry in sorted(target.iterdir())
            ]
        return json.dumps({"entries": entries}, indent=2)

    def _read_workspace_file(self, arguments: dict[str, Any]) -> str:
        target = self._resolve_workspace_path(arguments["path"])
        if not target.exists():
            raise ValueError(f"File does not exist: {arguments['path']}")
        if not target.is_file():
            raise ValueError(f"Path is not a file: {arguments['path']}")
        return json.dumps(
            {
                "path": str(target.relative_to(self.workspace_root)),
                "content": target.read_text(encoding="utf-8"),
            }
        )

    def _write_workspace_file(self, arguments: dict[str, Any]) -> str:
        target = self._resolve_workspace_path(arguments["path"])
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(arguments["content"], encoding="utf-8")
        return json.dumps({"status": "ok", "path": str(target.relative_to(self.workspace_root))})
