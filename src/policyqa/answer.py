"""Ask Gemini to answer from the retrieved chunks only, with citations."""

import re

from policyqa.chunking import cite

MODEL = "gemini-3.5-flash-lite"
NOT_FOUND = "The 2027 Budget Statement doesn't say."

SYSTEM_PROMPT = f"""You answer questions about Ghana's 2027 Budget Statement and Economic Policy.
Use ONLY the numbered sources given. Do not use anything you know from elsewhere.
After every fact, cite its source like [S1] or [S2].
Quote figures exactly as the source gives them, with units (GH¢, percent, million, billion).
If the sources do not answer the question, reply exactly: {NOT_FOUND}
Keep the answer short and plain: two to five sentences."""

CITE_RE = re.compile(r"\[S(\d+)\]")


def build_prompt(question, chunks):
    parts = []
    for i, chunk in enumerate(chunks, start=1):
        parts.append(f"[S{i}] ({cite(chunk)})\n{chunk['text']}")
    sources = "\n\n".join(parts)
    return f"Sources:\n\n{sources}\n\nQuestion: {question}"


def cited_sources(answer, chunks):
    """Which chunks the answer actually cites, in order, without repeats."""
    seen = []
    for match in CITE_RE.finditer(answer):
        n = int(match.group(1))
        if 1 <= n <= len(chunks) and n not in seen:
            seen.append(n)
    return [(n, chunks[n - 1]) for n in seen]


def ask_gemini(question, chunks, api_key, model=MODEL):
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model,
        contents=build_prompt(question, chunks),
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0,
            max_output_tokens=2048,
        ),
    )
    return (response.text or "").strip()
