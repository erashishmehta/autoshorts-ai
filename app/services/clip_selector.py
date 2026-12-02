import re
import traceback

from app.config import MIN_CLIP_LENGTH, MAX_CLIP_LENGTH, MAX_CLIPS
from app.utils.helpers import report
from app.services.ai_selector import select_clips_with_ai

# Number of transcript candidates sent to Ollama.
AI_CANDIDATE_LIMIT = 20

# Offer several possible lengths. These are candidate-generation targets, not
# content categories or user settings. Final boundaries are aligned to speech.
CANDIDATE_DURATIONS = (30, 45, 60, 75, 90, 120, 150, 180)
CANDIDATE_START_STEP = 15

# Prevent adjacent/overlapping clips from being selected.
MIN_CLIP_GAP_SECONDS = 0.0


# =====================================================
# SCORE INTERESTING MOMENTS
# =====================================================


def score_clip(segments):
    text = " ".join(segment["text"] for segment in segments).lower()
    words = re.findall(r"\b\w+\b", text)

    hooks = [
        "secret",
        "important",
        "mistake",
        "amazing",
        "never",
        "best",
        "why",
        "how",
        "truth",
        "surprising",
        "incredible",
        "problem",
    ]

    hook_score = sum(text.count(word) for word in hooks)
    question_score = text.count("?")

    return len(words) + hook_score * 5 + question_score * 3


# =====================================================
# CLIP SELECTION HELPERS
# =====================================================


def _clip_key(clip):
    """Create a stable key from a clip's time range."""
    try:
        return (round(float(clip["start"]), 3), round(float(clip["end"]), 3))
    except (KeyError, TypeError, ValueError):
        return None


def _normalise_ai_selection(ai_result, candidates):
    """Match AI output to the original candidates it was shown."""
    if not isinstance(ai_result, list):
        return []

    candidate_by_key = {
        _clip_key(candidate): candidate
        for candidate in candidates
        if _clip_key(candidate) is not None
    }

    normalised = []
    for item in ai_result:
        if not isinstance(item, dict):
            continue
        key = _clip_key(item)
        if key is not None and key in candidate_by_key:
            normalised.append(candidate_by_key[key])

    unique = []
    seen = set()
    for clip in normalised:
        key = _clip_key(clip)
        if key not in seen:
            seen.add(key)
            unique.append(clip)
    return unique


def _remove_overlapping_clips(clips, max_clips=MAX_CLIPS):
    """Keep the supplied order, removing overlapping clips."""
    selected = []

    for candidate in clips:
        start = float(candidate["start"])
        end = float(candidate["end"])

        overlaps = any(
            start < float(existing["end"]) + MIN_CLIP_GAP_SECONDS
            and end > float(existing["start"]) - MIN_CLIP_GAP_SECONDS
            for existing in selected
        )

        if not overlaps:
            selected.append(candidate)

        if len(selected) >= max_clips:
            break

    return selected


def _build_diverse_shortlist(candidates, limit=AI_CANDIDATE_LIMIT):
    """Keep multiple duration choices visible to the AI before filling by score."""
    ranked = sorted(candidates, key=lambda clip: clip["score"], reverse=True)
    selected = []
    selected_keys = set()

    # First pass: one strong candidate for each target duration.
    for target_duration in CANDIDATE_DURATIONS:
        match = next(
            (clip for clip in ranked if clip["target_duration"] == target_duration),
            None,
        )
        if match is not None:
            key = _clip_key(match)
            if key not in selected_keys:
                selected.append(match)
                selected_keys.add(key)

    # Second pass: add the strongest remaining candidates, including alternate
    # moments and durations, until the AI shortlist is full.
    for clip in ranked:
        if len(selected) >= limit:
            break
        key = _clip_key(clip)
        if key not in selected_keys:
            selected.append(clip)
            selected_keys.add(key)

    return selected[:limit]


# =====================================================
# TRANSCRIPT-ALIGNED CANDIDATE GENERATION
# =====================================================


def _generate_candidates(segments, duration):
    """Generate variable-length windows whose boundaries follow speech segments."""
    usable_segments = sorted(
        (
            segment
            for segment in segments
            if isinstance(segment, dict)
            and segment.get("text", "").strip()
            and isinstance(segment.get("start"), (int, float))
            and isinstance(segment.get("end"), (int, float))
            and segment["end"] > segment["start"]
        ),
        key=lambda segment: float(segment["start"]),
    )

    if not usable_segments:
        return []

    candidates = []
    seen = set()
    candidate_number = 1

    # Each nominal start is snapped to a nearby transcript segment start.
    # The end is independently snapped to the segment end nearest the target
    # duration, so a Short does not stop at an arbitrary 45-second boundary.
    for nominal_start in range(0, max(1, int(duration)), CANDIDATE_START_STEP):
        start_segment = min(
            usable_segments,
            key=lambda segment: abs(float(segment["start"]) - nominal_start),
        )
        clip_start = float(start_segment["start"])

        # Avoid creating duplicate windows from nearby nominal start points.
        for target_duration in CANDIDATE_DURATIONS:
            target_end = clip_start + target_duration
            eligible_ends = [
                segment
                for segment in usable_segments
                if clip_start + MIN_CLIP_LENGTH
                <= float(segment["end"])
                <= min(clip_start + MAX_CLIP_LENGTH, duration) + 0.01
            ]
            if not eligible_ends:
                continue

            end_segment = min(
                eligible_ends,
                key=lambda segment: abs(float(segment["end"]) - target_end),
            )
            clip_end = min(float(end_segment["end"]), float(duration))
            actual_duration = clip_end - clip_start

            if not MIN_CLIP_LENGTH <= actual_duration <= MAX_CLIP_LENGTH:
                continue

            key = (round(clip_start, 3), round(clip_end, 3))
            if key in seen:
                continue

            selected_segments = [
                segment
                for segment in usable_segments
                if float(segment["end"]) > clip_start
                and float(segment["start"]) < clip_end
            ]
            if not selected_segments:
                continue

            transcript = " ".join(
                segment["text"].strip() for segment in selected_segments
            ).strip()
            if not transcript:
                continue

            raw_score = score_clip(selected_segments)
            # Normalize to a per-minute score so longer excerpts do not win
            # simply because they contain more words.
            duration_factor = max(actual_duration / 60.0, 0.5)
            normalized_score = round(raw_score / duration_factor, 3)

            candidates.append(
                {
                    "id": candidate_number,
                    "start": round(clip_start, 3),
                    "end": round(clip_end, 3),
                    "duration": round(actual_duration, 3),
                    "target_duration": target_duration,
                    "score": normalized_score,
                    "text": transcript,
                }
            )
            seen.add(key)
            candidate_number += 1

    return candidates


# =====================================================
# FIND BEST CLIPS
# =====================================================


def find_best_clips(segments, duration, progress_callback=None):
    report(
        "Analyzing transcript for complete stories (30–180 second duration range)...",
        progress_callback,
    )

    if duration < MIN_CLIP_LENGTH:
        raise ValueError(
            f"Video must be at least {MIN_CLIP_LENGTH} seconds long to generate a Short."
        )

    candidates = _generate_candidates(segments, duration)

    if not candidates:
        report(
            "No transcript-aligned candidates between 30 seconds and 3 minutes were found.",
            progress_callback,
        )
        return []

    report(
        f"Generated {len(candidates)} transcript-aligned candidates with varied durations.",
        progress_callback,
    )

    ai_candidates = _build_diverse_shortlist(candidates)
    report(
        f"Sending {len(ai_candidates)} candidates with different durations to local AI...",
        progress_callback,
    )

    print("\n========== AI CANDIDATES ==========", flush=True)
    for candidate in ai_candidates:
        print(
            f"ID={candidate['id']} | "
            f"{candidate['start']:.1f}-{candidate['end']:.1f}s | "
            f"duration={candidate['duration']:.1f}s | "
            f"target={candidate['target_duration']}s | "
            f"score={candidate['score']} | "
            f"text={candidate['text'][:180]!r}",
            flush=True,
        )
    print("===================================\n", flush=True)

    selected_clips = []
    try:
        report(
            "Asking local AI to choose the best story and its natural duration...",
            progress_callback,
        )
        ai_result = select_clips_with_ai(ai_candidates)

        print("\n========== AI SELECTION RESULT ==========", flush=True)
        print(f"AI raw result: {ai_result!r}", flush=True)
        print("========================================\n", flush=True)

        selected_clips = _normalise_ai_selection(ai_result, ai_candidates)

        if selected_clips:
            report(
                f"AI selected {len(selected_clips)} candidate(s) with story-based durations.",
                progress_callback,
            )
        else:
            report(
                "AI returned no usable candidates. Rule-based fallback will be used.",
                progress_callback,
            )

    except Exception as error:
        print(f"[AutoShorts] AI selection raised an error: {error}", flush=True)
        traceback.print_exc()
        report(
            "AI selection failed. Rule-based fallback will be used.", progress_callback
        )

    if not selected_clips:
        report("Selecting clips with rule-based fallback...", progress_callback)
        ranked_candidates = sorted(
            candidates,
            key=lambda clip: clip["score"],
            reverse=True,
        )
        selected_clips = _remove_overlapping_clips(
            ranked_candidates,
            max_clips=MAX_CLIPS,
        )
        selection_method = "RULE-BASED FALLBACK"
    else:
        selected_clips = _remove_overlapping_clips(
            selected_clips,
            max_clips=MAX_CLIPS,
        )
        selection_method = "OLLAMA AI"

    selected_clips.sort(key=lambda clip: float(clip["start"]))

    print(f"\n[AutoShorts] FINAL SELECTION METHOD: {selection_method}", flush=True)
    for index, clip in enumerate(selected_clips, start=1):
        print(
            f"[AutoShorts] Final clip {index}: "
            f"ID={clip.get('id')} "
            f"{clip['start']:.1f}-{clip['end']:.1f}s "
            f"duration={clip['end'] - clip['start']:.1f}s "
            f"score={clip.get('score')}",
            flush=True,
        )

    report(
        f"Selected {len(selected_clips)} clips using {selection_method}.",
        progress_callback,
    )
    return selected_clips
