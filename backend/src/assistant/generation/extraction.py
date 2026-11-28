"""Extract source without evaluating or executing it."""

import ast
import re


class ExtractionError(ValueError):
    """Response does not contain a single unambiguous Python candidate."""


def extract_candidate(response: str) -> str:
    text = response.strip()
    if "```" in text:
        blocks = re.findall(r"```([^\n`]*)\n(.*?)```", text, flags=re.DOTALL)
        python_blocks = [body for tag, body in blocks if tag.strip().lower() in ("", "python", "py")]
        if len(python_blocks) != 1 or text.count("```") != 2 * len(blocks):
            raise ExtractionError("ambiguous or incomplete code fences")
        text = python_blocks[0].strip()
    if not text:
        raise ExtractionError("empty candidate")
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise ExtractionError("invalid Python source") from exc
    if not tree.body:
        raise ExtractionError("candidate has no statements")
    return text
