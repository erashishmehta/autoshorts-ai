"""Context-aware local Ollama selection for YouTube Shorts candidates."""

import json
import urllib.request

from app.config import MAX_CLIPS, MIN_CLIP_LENGTH, MAX_CLIP_LENGTH

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "qwen2.5:3b"


def build_selection_prompt(candidates):
    prompt_candidates = []

    for index, candidate in enumerate(candidates):
        prompt_candidates.append(
            {
                "index": index,
                "start_seconds": candidate.get("start"),
                "end_seconds": candidate.get("end"),
                "duration_seconds": candidate.get("duration"),
                "transcript": candidate.get("text", ""),
            }
        )

    return f"""
You are an experienced YouTube Shorts editor.

Select up to {MAX_CLIPS} of the supplied candidates.

Rules:
- Every selected clip must be between {MIN_CLIP_LENGTH} and {MAX_CLIP_LENGTH} seconds.
- Prefer complete ideas, stories, explanations, and conversations.
- A clip should include enough context to understand what is happening.
- Prefer a natural ending, payoff, or conclusion.
- Reject clips that begin or end in the middle of an important thought.
- Avoid repeated or overlapping moments.
- Do not invent candidate indexes.
- Do not return candidate objects or transcripts.
- Return only the candidate indexes in selected_ids.
- If no candidate is suitable, return an empty list.

CANDIDATES:
{json.dumps(prompt_candidates, ensure_ascii=False)}
""".strip()


def _get_selected_ids(answer, candidates):
    """Normalize supported Ollama response formats."""

    if not isinstance(answer, dict):
        raise ValueError("AI response must be a JSON object.")

    if isinstance(answer.get("selected_ids"), list):
        return answer["selected_ids"]

    # Compatibility with the alternate key returned by earlier tests.
    if isinstance(answer.get("scriptIndex"), list):
        print(
            "[AI DEBUG] Ollama used scriptIndex instead of selected_ids.",
            flush=True,
        )
        return answer["scriptIndex"]

    # Compatibility with Ollama returning one complete candidate object.
    if isinstance(answer.get("index"), int):
        index = answer["index"]

        if 0 <= index < len(candidates):
            candidate = candidates[index]

            # Confirm that the returned index matches the candidate.
            returned_start = answer.get("start_seconds")
            returned_end = answer.get("end_seconds")

            if (
                isinstance(returned_start, (int, float))
                and isinstance(returned_end, (int, float))
                and abs(returned_start - candidate["start"]) < 0.1
                and abs(returned_end - candidate["end"]) < 0.1
            ):
                print(
                    "[AI DEBUG] Ollama returned one candidate object; "
                    f"accepted candidate index {index}.",
                    flush=True,
                )
                return [index]

        raise ValueError(f"Ollama returned an invalid candidate object: index={index}")

    raise ValueError(
        f"AI response has no usable selection. Returned keys: {list(answer.keys())}"
    )


def ask_local_ai(candidates):
    prompt = build_selection_prompt(candidates)

    # Constrain Ollama to the exact response structure we need.
    response_schema = {
        "type": "object",
        "properties": {
            "selected_ids": {
                "type": "array",
                "items": {"type": "integer"},
                "maxItems": MAX_CLIPS,
                "uniqueItems": True,
            }
        },
        "required": ["selected_ids"],
        "additionalProperties": False,
    }

    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "format": response_schema,
        "options": {"temperature": 0},
    }

    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )

    print("[AI DEBUG] Sending request to Ollama...", flush=True)

    with urllib.request.urlopen(request, timeout=180) as response:
        raw_response = response.read().decode("utf-8")

    print("[AI DEBUG] Raw HTTP response:", flush=True)
    print(raw_response[:8000], flush=True)

    result = json.loads(raw_response)

    if not isinstance(result, dict):
        raise ValueError("Ollama HTTP response is not a JSON object.")

    response_text = result.get("response")

    print("[AI DEBUG] Ollama response field:", repr(response_text), flush=True)

    if not isinstance(response_text, str) or not response_text.strip():
        raise ValueError("Ollama returned an empty or missing response field.")

    answer = json.loads(response_text)

    print("[AI DEBUG] Parsed JSON:", repr(answer), flush=True)

    selected_ids = _get_selected_ids(answer, candidates)

    if not isinstance(selected_ids, list):
        raise ValueError("Selected IDs must be a list.")

    print("[AI DEBUG] Selected IDs:", repr(selected_ids), flush=True)

    return selected_ids


def select_clips_with_ai(candidates):
    if not candidates:
        return []

    try:
        print("[AutoShorts] Asking Ollama to select clips...", flush=True)

        selected_ids = ask_local_ai(candidates)

        selected = []
        seen = set()

        for index in selected_ids:
            if (
                isinstance(index, bool)
                or not isinstance(index, int)
                or index < 0
                or index >= len(candidates)
                or index in seen
            ):
                print(
                    f"[AI DEBUG] Rejected candidate index: {index!r}",
                    flush=True,
                )
                continue

            seen.add(index)
            selected.append(candidates[index])

        print(
            f"[AI DEBUG] Accepted {len(selected)} of {len(selected_ids)} returned IDs.",
            flush=True,
        )

        selected.sort(key=lambda clip: clip["start"])
        final = []

        for clip in selected:
            overlaps = any(
                clip["start"] < existing["end"] and clip["end"] > existing["start"]
                for existing in final
            )

            if not overlaps:
                final.append(clip)

            if len(final) >= MAX_CLIPS:
                break

        print(
            f"[AutoShorts] Ollama selected {len(final)} clips.",
            flush=True,
        )

        return final

    except Exception as error:
        print(
            f"[AutoShorts] AI selection failed: {type(error).__name__}: {error}",
            flush=True,
        )
        return []
