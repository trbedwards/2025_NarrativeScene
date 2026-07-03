"""
llm_cli.py — run LLM prompts through a locally installed AI CLI instead of API keys.

Supported backends (first one found on PATH is used, or set LLM_CLI to force one):
  - claude : Claude Code        (npm install -g @anthropic-ai/claude-code,  auth: `claude` -> /login)
  - codex  : OpenAI Codex CLI   (npm install -g @openai/codex,              auth: `codex login`)
  - gemini : Gemini CLI         (npm install -g @google/gemini-cli,         auth: run `gemini` once)

Environment variables:
  LLM_CLI        - force a backend: "claude", "codex", or "gemini"
  LLM_CLI_MODEL  - optional model override passed to the CLI (e.g. "claude-sonnet-4-5",
                   "gpt-5-codex", "gemini-2.5-pro"). Leave unset to use the CLI's default.

Notes:
  - The CLIs authenticate via your subscription login (Claude Pro/Max, ChatGPT,
    Google account), so no OPENAI_API_KEY / sk.py is needed anywhere.
  - Sampling temperature is not configurable through these CLIs; the old
    langchain `temperature=` settings no longer apply.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

BACKENDS = ("claude", "codex", "gemini")


def detect_backend():
    """Pick the backend from LLM_CLI, or the first supported CLI found on PATH."""
    forced = os.environ.get("LLM_CLI", "").strip().lower()
    if forced:
        if forced not in BACKENDS:
            raise ValueError(f"LLM_CLI must be one of {BACKENDS}, got {forced!r}")
        if shutil.which(forced) is None:
            raise RuntimeError(
                f"LLM_CLI={forced} but the '{forced}' executable is not on PATH. "
                f"Install it first (see llm_cli.py header)."
            )
        return forced
    for name in BACKENDS:
        if shutil.which(name):
            return name
    raise RuntimeError(
        "No supported AI CLI found on PATH. Install one of: "
        "claude (npm i -g @anthropic-ai/claude-code), "
        "codex (npm i -g @openai/codex), "
        "gemini (npm i -g @google/gemini-cli)."
    )


def llm_generate(prompt, backend=None, model=None, timeout=600):
    """Send a prompt to the chosen CLI and return the model's text response."""
    backend = backend or detect_backend()
    model = model or os.environ.get("LLM_CLI_MODEL") or None

    if backend == "claude":
        cmd = ["claude", "-p", "--output-format", "text"]
        if model:
            cmd += ["--model", model]
        result = subprocess.run(
            cmd, input=prompt, capture_output=True, text=True, timeout=timeout
        )
        _check(result, backend)
        return result.stdout.strip()

    if backend == "codex":
        # --output-last-message gives just the final answer, without the
        # session/reasoning log codex exec prints to stdout.
        with tempfile.NamedTemporaryFile(
            mode="r", suffix=".txt", delete=False
        ) as tmp:
            out_path = tmp.name
        try:
            cmd = [
                "codex", "exec",
                "--skip-git-repo-check",
                "--output-last-message", out_path,
            ]
            if model:
                cmd += ["-m", model]
            cmd.append(prompt)
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=timeout
            )
            _check(result, backend)
            with open(out_path, "r", encoding="utf-8") as f:
                return f.read().strip()
        finally:
            os.unlink(out_path)

    if backend == "gemini":
        cmd = ["gemini"]
        if model:
            cmd += ["-m", model]
        result = subprocess.run(
            cmd, input=prompt, capture_output=True, text=True, timeout=timeout
        )
        _check(result, backend)
        return result.stdout.strip()

    raise ValueError(f"Unknown backend: {backend}")


def _check(result, backend):
    if result.returncode != 0:
        raise RuntimeError(
            f"{backend} CLI failed (exit {result.returncode}):\n"
            f"{result.stderr.strip() or result.stdout.strip()}"
        )


def extract_json(text):
    """Parse JSON from an LLM response, tolerating ```json fences and prose
    around the payload. Returns the parsed object (dict or list)."""
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # fall back to the outermost [] or {} block
    for open_ch, close_ch in (("[", "]"), ("{", "}")):
        start, end = text.find(open_ch), text.rfind(close_ch)
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError(f"No parseable JSON found in response:\n{text[:500]}")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        chosen = detect_backend()
        print(f"Backend: {chosen}")
        reply = llm_generate("Reply with exactly the word: PONG", backend=chosen)
        print(f"Reply: {reply}")
        sys.exit(0 if "PONG" in reply else 1)
    print(__doc__)
