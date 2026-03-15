from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from openai import APIConnectionError, APIStatusError, AuthenticationError, OpenAI, RateLimitError

from agent.tools import ToolRegistry


DEFAULT_OPENAI_MODEL = "gpt-5"
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
DEFAULT_INSTRUCTIONS = """You are a helpful local workspace agent.

Be concise, accurate, and proactive. Use tools when you need current workspace
state or need to read or write files. Before writing files, make sure the user
has asked for a change or the action is clearly needed to complete the request.
When you use workspace tools, explain what you changed or found in plain language.
"""


def load_dotenv(dotenv_path: Path) -> None:
    if not dotenv_path.exists():
        return

    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        if key and key not in os.environ:
            os.environ[key] = value


class StarterAgent:
    def __init__(
        self,
        workspace_root: Path,
        model: str | None = None,
        instructions: str = DEFAULT_INSTRUCTIONS,
    ) -> None:
        load_dotenv(workspace_root / ".env")
        self.workspace_root = workspace_root.resolve()
        self.instructions = instructions
        self.provider = self._detect_provider()
        self.model = model or self._default_model_for_provider()
        self.client = self._build_client()
        self.tools = ToolRegistry(self.workspace_root)
        self.previous_response_id: str | None = None
        self.supports_response_state = self.provider == "openai"
        self.chat_history: list[dict[str, Any]] = []

    def ask(self, message: str) -> str:
        if self.provider == "groq":
            return self._ask_with_groq(message)

        try:
            response = self.client.responses.create(**self._response_request(input_value=message))
        except RateLimitError as exc:
            return self._format_api_error(exc)
        except (AuthenticationError, APIConnectionError, APIStatusError) as exc:
            return self._format_api_error(exc)

        while True:
            tool_outputs = self._run_tool_calls(response.output)
            if not tool_outputs:
                self.previous_response_id = response.id
                return response.output_text

            try:
                response = self.client.responses.create(
                    **self._response_request(
                        input_value=tool_outputs,
                        previous_response_id=response.id,
                    )
                )
            except RateLimitError as exc:
                return self._format_api_error(exc)
            except (AuthenticationError, APIConnectionError, APIStatusError) as exc:
                return self._format_api_error(exc)

    def _run_tool_calls(self, items: list[Any]) -> list[dict[str, str]]:
        outputs: list[dict[str, str]] = []
        for item in items:
            if getattr(item, "type", None) != "function_call":
                continue

            try:
                parsed_arguments = json.loads(item.arguments)
                result = self.tools.call(item.name, parsed_arguments)
            except Exception as exc:  # noqa: BLE001
                result = json.dumps({"error": str(exc)})

            outputs.append(
                {
                    "type": "function_call_output",
                    "call_id": item.call_id,
                    "output": result,
                }
            )
        return outputs

    def _ask_with_groq(self, message: str) -> str:
        messages = [
            {"role": "system", "content": self.instructions},
            *self.chat_history,
            {"role": "user", "content": message},
        ]

        while True:
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    tools=self.tools.chat_completion_schema(),
                    tool_choice="auto",
                )
            except RateLimitError as exc:
                return self._format_api_error(exc)
            except (AuthenticationError, APIConnectionError, APIStatusError) as exc:
                return self._format_api_error(exc)

            assistant_message = response.choices[0].message
            tool_calls = assistant_message.tool_calls or []

            assistant_payload: dict[str, Any] = {
                "role": "assistant",
                "content": assistant_message.content or "",
            }
            if tool_calls:
                assistant_payload["tool_calls"] = [
                    {
                        "id": tool_call.id,
                        "type": "function",
                        "function": {
                            "name": tool_call.function.name,
                            "arguments": tool_call.function.arguments,
                        },
                    }
                    for tool_call in tool_calls
                ]
            messages.append(assistant_payload)

            if not tool_calls:
                self.chat_history.extend(
                    [
                        {"role": "user", "content": message},
                        {"role": "assistant", "content": assistant_message.content or ""},
                    ]
                )
                return assistant_message.content or ""

            for tool_call in tool_calls:
                try:
                    parsed_arguments = json.loads(tool_call.function.arguments)
                    result = self.tools.call(tool_call.function.name, parsed_arguments)
                except Exception as exc:  # noqa: BLE001
                    result = json.dumps({"error": str(exc)})

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "name": tool_call.function.name,
                        "content": result,
                    }
                )

    def _format_api_error(self, exc: Exception) -> str:
        if isinstance(exc, RateLimitError):
            return (
                f"{self.provider_name} API error: quota or rate limit exceeded. "
                "Check your API key, project, billing, and usage limits, then try again."
            )
        if isinstance(exc, AuthenticationError):
            return (
                f"{self.provider_name} API error: authentication failed. "
                f"Check the {self.api_key_env_var} value in your .env file."
            )
        if isinstance(exc, APIConnectionError):
            return f"{self.provider_name} API error: could not reach the API. Check your internet connection and try again."
        if isinstance(exc, APIStatusError):
            details = self._extract_api_error_details(exc)
            if details:
                return f"{self.provider_name} API error: {details}"
            return f"{self.provider_name} API error: request failed with status {exc.status_code}. Please try again."
        return f"{self.provider_name} API error: {exc}"

    @property
    def provider_name(self) -> str:
        return "Groq" if self.provider == "groq" else "OpenAI"

    @property
    def api_key_env_var(self) -> str:
        return "GROQ_API_KEY" if self.provider == "groq" else "OPENAI_API_KEY"

    def _detect_provider(self) -> str:
        if os.environ.get("GROQ_API_KEY"):
            return "groq"
        return "openai"

    def _default_model_for_provider(self) -> str:
        if self.provider == "groq":
            return DEFAULT_GROQ_MODEL
        return DEFAULT_OPENAI_MODEL

    def _build_client(self) -> OpenAI:
        if self.provider == "groq":
            return OpenAI(
                api_key=os.environ.get("GROQ_API_KEY"),
                base_url="https://api.groq.com/openai/v1",
            )
        return OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

    def _response_request(
        self,
        input_value: str | list[dict[str, str]],
        previous_response_id: str | None = None,
    ) -> dict[str, Any]:
        request: dict[str, Any] = {
            "model": self.model,
            "instructions": self.instructions,
            "input": input_value,
            "tools": self.tools.schema(),
        }
        if self.supports_response_state and previous_response_id:
            request["previous_response_id"] = previous_response_id
        return request

    def _extract_api_error_details(self, exc: APIStatusError) -> str | None:
        response = getattr(exc, "response", None)
        if response is None:
            return None

        try:
            payload = response.json()
        except Exception:  # noqa: BLE001
            return None

        error = payload.get("error")
        if isinstance(error, dict):
            message = error.get("message")
            if isinstance(message, str) and message:
                return message
        return None
