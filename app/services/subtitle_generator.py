
"""Professional ASS subtitles with karaoke highlighting and pop animations."""

from pathlib import Path


# Words that receive additional visual emphasis.
EMPHASIS_WORDS = {
    "wow", "what", "why", "wait", "look", "never",
    "finally", "secret", "revealed", "surprise", "danger",
    "win", "lost", "amazing", "crazy", "seriously",
    "incredible", "unbelievable", "destroyed", "eliminated",
    "caught", "found", "saved", "impossible", "really",
    "best", "worst", "biggest", "first", "last",
}

MAX_WORDS_PER_LINE = 5
MAX_CHARS_PER_LINE = 27


def ass_timestamp(seconds):
    """Format seconds as ASS timestamp: H:MM:SS.cc."""
    seconds = max(0, float(seconds))
    centiseconds = int(seconds * 100)

    hours = centiseconds // 360000
    minutes = (centiseconds // 6000) % 60
    secs = (centiseconds // 100) % 60
    cs = centiseconds % 100

    return f"{hours}:{minutes:02}:{secs:02}.{cs:02}"


def escape_ass_text(text):
    """Escape special ASS characters."""
    text = str(text).replace("\\", r"\\")
    text = text.replace("{", r"\{").replace("}", r"\}")
    return text.replace("\n", r"\N")


def is_emphasis_word(text):
    """Check whether a word should receive additional emphasis."""
    cleaned = "".join(
        character for character in text.lower()
        if character.isalnum()
    )
    return cleaned in EMPHASIS_WORDS


def group_words(words):
    """Group words into readable caption lines."""
    groups = []
    current_group = []
    current_length = 0

    for word in words:
        word_length = len(word["text"])

        would_exceed_length = (
            current_group
            and current_length + word_length + 1 > MAX_CHARS_PER_LINE
        )

        would_exceed_count = (
            len(current_group) >= MAX_WORDS_PER_LINE
        )

        if would_exceed_length or would_exceed_count:
            groups.append(current_group)
            current_group = []
            current_length = 0

        current_group.append(word)
        current_length += word_length + (1 if len(current_group) > 1 else 0)

    if current_group:
        groups.append(current_group)

    return groups


def create_ass(segments, clip, output_path, progress_callback=None):
    """Create professional word-highlighted ASS subtitles."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    message = f"Creating professional subtitles: {output_path.name}"
    print(f"[AutoShorts] {message}", flush=True)

    if progress_callback:
        progress_callback(message)

    header = r"""[Script Info]
Title: AutoShorts Professional Subtitles
ScriptType: v4.00+
WrapStyle: 2
ScaledBorderAndShadow: yes
PlayResX: 1080
PlayResY: 1920

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,72,&H0000FFFF,&H00FFFFFF,&H00000000,&H80000000,1,0,0,0,100,100,0,0,1,5,2,2,75,75,180,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    entries = []

    for segment in segments:
        segment_start = float(segment["start"])
        segment_end = float(segment["end"])

        clip_start = float(clip["start"])
        clip_end = float(clip["end"])

        start = max(segment_start, clip_start)
        end = min(segment_end, clip_end)

        if end <= start:
            continue

        words = segment.get("words") or []

        # Fallback for segments without word timestamps.
        if not words:
            text = escape_ass_text(segment.get("text", "").strip())

            if text:
                animated_text = (
                    r"{\fscx92\fscy92"
                    r"\t(0,140,\fscx100\fscy100)}"
                    + text
                )

                entries.append(
                    f"Dialogue: 0,"
                    f"{ass_timestamp(start - clip_start)},"
                    f"{ass_timestamp(end - clip_start)},"
                    f"Default,,0,0,0,,{animated_text}"
                )

            continue

        valid_words = []

        for word in words:
            word_start = max(float(word["start"]), clip_start)
            word_end = min(float(word["end"]), clip_end)
            word_text = str(word.get("text", "")).strip()

            if word_end <= word_start or not word_text:
                continue

            valid_words.append(
                {
                    "start": word_start,
                    "end": word_end,
                    "text": word_text,
                }
            )

        # Create short, readable caption lines.
        for group in group_words(valid_words):
            if not group:
                continue

            line_start = group[0]["start"]
            line_end = group[-1]["end"]

            karaoke_text = []

            for word in group:
                duration = max(
                    1,
                    round((word["end"] - word["start"]) * 100),
                )

                safe_word = escape_ass_text(word["text"])

                if is_emphasis_word(word["text"]):
                    # Cyan emphasis, slightly larger font.
                    styled_word = (
                        f"{{\\k{duration}"
                        r"\fs82"
                        r"\b1"
                        r"\1c&H00FFFF00&}"
                        f"{safe_word}"
                        r"{\rDefault}"
                    )
                else:
                    styled_word = (
                        f"{{\\k{duration}}}{safe_word}"
                    )

                karaoke_text.append(styled_word)

            # Subtle scale-up animation when the caption appears.
            pop_animation = (
                r"{\fscx92\fscy92"
                r"\t(0,140,\fscx100\fscy100)}"
            )

            text = pop_animation + " ".join(karaoke_text)

            entries.append(
                f"Dialogue: 0,"
                f"{ass_timestamp(line_start - clip_start)},"
                f"{ass_timestamp(line_end - clip_start)},"
                f"Default,,0,0,0,,{text}"
            )

    output_path.write_text(
        header + "\n".join(entries) + "\n",
        encoding="utf-8",
    )

    message = f"Professional subtitle file created: {output_path.name}"
    print(f"[AutoShorts] {message}", flush=True)

    if progress_callback:
        progress_callback(message)

    return output_path
