
"""ASS subtitle generation with word-level karaoke highlighting."""

from pathlib import Path
import re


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


def split_word_text(text):
    """Split text into words while preserving punctuation."""
    return re.findall(r"\S+", str(text).strip())


def create_ass(segments, clip, output_path, progress_callback=None):
    """Create word-highlighted ASS subtitles for one clip."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    message = f"Creating animated subtitles: {output_path.name}"
    print(f"[AutoShorts] {message}", flush=True)

    if progress_callback:
        progress_callback(message)

    header = """[Script Info]
Title: AutoShorts Animated Subtitles
ScriptType: v4.00+
WrapStyle: 2
ScaledBorderAndShadow: yes
PlayResX: 1080
PlayResY: 1920

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,68,&H0000FFFF,&H00FFFFFF,&H00000000,&H80000000,1,0,0,0,100,100,0,0,1,4,1,2,80,80,180,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    entries = []

    for segment in segments:
        segment_start = float(segment["start"])
        segment_end = float(segment["end"])

        start = max(segment_start, float(clip["start"]))
        end = min(segment_end, float(clip["end"]))

        if end <= start:
            continue

        words = segment.get("words") or []

        # Fallback for segments without word-level timestamps.
        if not words:
            text = escape_ass_text(segment.get("text", "").strip())

            if text:
                entries.append(
                    f"Dialogue: 0,{ass_timestamp(start - clip['start'])},"
                    f"{ass_timestamp(end - clip['start'])},"
                    f"Default,,0,0,0,,{text}"
                )
            continue

        # Keep only words that overlap the current clip.
        valid_words = []

        for word in words:
            word_start = max(float(word["start"]), float(clip["start"]))
            word_end = min(float(word["end"]), float(clip["end"]))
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

        # Group words into short caption lines.
        for offset in range(0, len(valid_words), 5):
            group = valid_words[offset:offset + 5]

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

                karaoke_text.append(
                    f"{{\\k{duration}}}{safe_word}"
                )

            text = " ".join(karaoke_text)

            entries.append(
                f"Dialogue: 0,"
                f"{ass_timestamp(line_start - clip['start'])},"
                f"{ass_timestamp(line_end - clip['start'])},"
                f"Default,,0,0,0,,{text}"
            )

    output_path.write_text(
        header + "\n".join(entries) + "\n",
        encoding="utf-8",
    )

    message = f"Animated subtitle file created: {output_path.name}"
    print(f"[AutoShorts] {message}", flush=True)

    if progress_callback:
        progress_callback(message)

    return output_path
