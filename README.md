# Starter Agent

A from-scratch Python agent you can run locally in the terminal. It uses the
OpenAI Python SDK with the Responses API pattern and can work with either
OpenAI or Groq, plus a few safe workspace tools so the agent can inspect and
edit files inside this project.

## What it does

- Starts an interactive CLI chat loop
- Maintains conversation state across turns
- Lets the model call local tools to:
  - get the current time
  - list files in the workspace
  - read text files in the workspace
  - write text files in the workspace
- Blocks path traversal outside the workspace root

## Project structure

```text
.
├── agent
│   ├── __init__.py
│   ├── core.py
│   └── tools.py
├── tests
│   └── test_tools.py
├── .env.example
├── main.py
├── README.md
└── requirements.txt
```

## Setup

1. Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Create your env file:

```bash
cp .env.example .env
```

4. Add one API key to `.env`.

For OpenAI:

```bash
OPENAI_API_KEY=your_api_key_here
```

For Groq:

```bash
GROQ_API_KEY=your_api_key_here
```

## Run

```bash
python3 main.py
```

If `GROQ_API_KEY` is set, the app automatically uses Groq's OpenAI-compatible
endpoint. Otherwise it uses OpenAI.

You can also choose a different model:

```bash
python3 main.py --model gpt-5
```

Example Groq model:

```bash
python3 main.py --model llama-3.3-70b-versatile
```

## Example prompts

- `Summarize the files in this workspace.`
- `Create a TODO.md with three launch tasks for this project.`
- `Read README.md and rewrite it to be more beginner friendly.`

## Notes

This starter uses provider-specific tool-calling flows:

- OpenAI uses the Responses API with `input`, `instructions`, and `tools`
- Groq uses the OpenAI-compatible Chat Completions API for local tool calling
- In both cases, the app executes returned tool calls locally and loops until the model returns a final answer

Provider notes:

- OpenAI uses `previous_response_id` to preserve response state across turns.
- Groq uses its OpenAI-compatible API base URL and the Chat Completions tool-calling format.

Official references:

- [Responses API](https://platform.openai.com/docs/api-reference/responses/create)
- [Function calling](https://platform.openai.com/docs/guides/function-calling)
- [Groq OpenAI Compatibility](https://console.groq.com/docs/openai)
