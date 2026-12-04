"""Context-aware local Ollama selection for YouTube Shorts candidates."""

import json
import urllib.request

from app.config import MAX_CLIPS, MIN_CLIP_LENGTH, MAX_CLIP_LENGTH, OLLAMA_MODEL

OLLAMA_URL = "http://localhost:11434/api/generate"


def build_selection_prompt(candidates):
    prompt_candidates = []

    for index, candidate in enumerate(candidates):
        prompt_candidates.append(
            {
                "index": index,
                "duration_seconds": candidate.get("duration"),
                "hook_score": candidate.get("score"),
                "opening_line": candidate.get("opening", ""),
                "transcript": candidate.get("text", ""),
            }
        )

    return f"""
You are an editor who cuts videos into YouTube Shorts that people finish.

Select up to {MAX_CLIPS} candidates. Rank the strongest hook first.

A stranger must understand the clip with no other context.
The first sentence must be the claim, conflict, or question.
Reject greetings, filler, and slow setups ("hey guys", "welcome back", "so today", "um").
Prefer a clip that pays off before it ends.
Prefer 20 to 40 seconds. Allowed length is {MIN_CLIP_LENGTH} to {MAX_CLIP_LENGTH} seconds.
One idea per clip. Skip overlapping moments.
hook_score is a hint. Trust the opening line when they disagree.
Do not invent indexes.

For each pick return:
- index: the candidate index
- hook: on-screen text for the first 2 seconds, 8 words or fewer, no hashtags
- title: under 50 characters, written so someone would tap it

If none qualify, return an empty clips list.

CANDIDATES:
{json.dumps(prompt_candidates, ensure_ascii=False)}
""".strip()


def _clean_line(value, limit):
    text = " ".join(str(value or "").split()).strip("\"'")
    return text[:limit].rstrip()


def _selection_from_item(item):
    """Turn one model object into an index plus packaging lines."""
    if isinstance(item, bool):
        return None
    if isinstance(item, int):
        return {"index": item, "hook": "", "title": ""}
    if not isinstance(item, dict):
        return None

    index = item.get("index", item.get("id"))
    if isinstance(index, bool) or not isinstance(index, int):
        return None

    return {
        "index": index,
        "hook": _clean_line(item.get("hook") or item.get("hook_line"), 80),
        "title": _clean_line(item.get("title"), 50),
    }


def _get_selections(answer, candidates):
    """Normalize supported Ollama response formats.

    Returns a list of {index, hook, title} in the model's rank order.
    """
    if not isinstance(answer, dict):
        raise ValueError("AI response must be a JSON object.")

    raw_items = None
    if isinstance(answer.get("clips"), list):
        raw_items = answer["clips"]
    elif isinstance(answer.get("selected_ids"), list):
        print("[AI DEBUG] Ollama returned selected_ids without packaging.", flush=True)
        raw_items = answer["selected_ids"]
    elif isinstance(answer.get("scriptIndex"), list):
        print("[AI DEBUG] Ollama used scriptIndex instead of clips.", flush=True)
        raw_items = answer["scriptIndex"]
    elif isinstance(answer.get("index"), int):
        index = answer["index"]
        if not 0 <= index < len(candidates):
            raise ValueError(f"Ollama returned an invalid candidate index: {index}")
        print(
            f"[AI DEBUG] Ollama returned one candidate object; accepted index {index}.",
            flush=True,
        )
        raw_items = [answer]

    if raw_items is None:
        raise ValueError(
            f"AI response has no usable selection. Returned keys: {list(answer.keys())}"
        )

    selections = []
    for item in raw_items:
        selection = _selection_from_item(item)
        if selection is None:
            print(f"[AI DEBUG] Skipped unreadable selection item: {item!r}", flush=True)
            continue
        selections.append(selection)
    return selections


def ask_local_ai(candidates):
    prompt = build_selection_prompt(candidates)

    # Constrain Ollama to the exact response structure we need.
    response_schema = {
        "type": "object",
        "properties": {
            "clips": {
                "type": "array",
                "maxItems": MAX_CLIPS,
                "items": {
                    "type": "object",
                    "properties": {
                        "index": {"type": "integer"},
                        "hook": {"type": "string"},
                        "title": {"type": "string"},
                    },
                    "required": ["index", "hook", "title"],
                },
            }
        },
        "required": ["clips"],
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

    selections = _get_selections(answer, candidates)

    if not isinstance(selections, list):
        raise ValueError("Selections must be a list.")

    print("[AI DEBUG] Selections:", repr(selections), flush=True)

    return selections


def select_clips_with_ai(candidates):
    if not candidates:
        return []

    try:
        print(
            f"[AutoShorts] Asking Ollama ({OLLAMA_MODEL}) to select clips...",
            flush=True,
        )

        selections = ask_local_ai(candidates)

        selected = []
        seen = set()

        for selection in selections:
            index = selection.get("index")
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
            clip = dict(candidates[index])
            if selection.get("hook"):
                clip["hook"] = selection["hook"]
            if selection.get("title"):
                clip["title"] = selection["title"]
            selected.append(clip)

        print(
            f"[AI DEBUG] Accepted {len(selected)} of {len(selections)} returned clips.",
            flush=True,
        )

        # Keep the model's rank so the first file is the strongest hook.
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
