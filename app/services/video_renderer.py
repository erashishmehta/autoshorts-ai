"""FFmpeg-based vertical video rendering with automatic speaker tracking."""

from pathlib import Path

from app.services.face_tracker import (
    build_crop_x_expression,
    build_zoom_keyframes,
    build_zoom_expression,
    detect_face_crop_keyframes,
)
from app.utils.ffmpeg import FFMPEG_BIN, run_command
from app.utils.helpers import report


def generate_video(
    video_path,
    clip,
    subtitle_file,
    output_file,
    output_dir,
    progress_callback=None,
    segments=None,
):
    """Render a vertical Short with face tracking and dynamic zoom."""

    video_path = Path(video_path)
    subtitle_file = Path(subtitle_file)
    output_file = Path(output_file)
    output_dir = Path(output_dir)

    segments = segments or []

    report(f"Exporting {output_file.name} with FFmpeg...", progress_callback)

    # Step 1: Detect speaker position throughout the clip.
    keyframes = detect_face_crop_keyframes(video_path, clip, progress_callback)

    crop_expression = build_crop_x_expression(keyframes)

    if crop_expression is None:
        report(
            "Using centre crop fallback because no face was detected.",
            progress_callback,
        )

    elif len(keyframes) > 1:
        report(
            f"Dynamic speaker tracking enabled with {len(keyframes)} crop keyframes.",
            progress_callback,
        )

    else:
        report("Using detected face position for this clip.", progress_callback)

    # Step 2: Generate zoom keyframes from transcript segments.
    zoom_keyframes = build_zoom_keyframes(segments, clip)
    zoom_expression = build_zoom_expression(zoom_keyframes)

    has_dynamic_zoom = any(zoom > 1.001 for _, zoom in zoom_keyframes)

    if has_dynamic_zoom:
        report(
            f"Dynamic zoom enabled with {len(zoom_keyframes)} zoom keyframes.",
            progress_callback,
        )
    else:
        report(
            "No emphasis moments detected; keeping normal zoom.",
            progress_callback,
        )

    # Step 3: Calculate horizontal crop position.
    # Face-tracking coordinates are based on the original scaled frame.
    if crop_expression is None:
        crop_expression = f"(in_w/({zoom_expression})-1080)/2"

    zoomed_crop_x = (
        f"max(0\\,min(in_w-1080\\,"
        f"(({crop_expression})+540)*({zoom_expression})-540))"
    )

    # Step 4: Apply base scaling, dynamic zoom, face-aware crop and subtitles.
    filter_value = (
        "scale=1080:1920:force_original_aspect_ratio=increase,"
        f"scale=w='trunc(iw*({zoom_expression})/2)*2':"
        f"h='trunc(ih*({zoom_expression})/2)*2':eval=frame,"
        f"crop=1080:1920:"
        f"x='{zoomed_crop_x}':"
        "y='(in_h-1920)/2',"
        f"subtitles=filename={subtitle_file.name}"
    )

    # Step 5: Render the final video.
    run_command(
        [
            FFMPEG_BIN,
            "-y",
            "-ss",
            str(clip["start"]),
            "-i",
            str(video_path),
            "-t",
            str(clip["end"] - clip["start"]),
            "-map",
            "0:v:0",
            "-map",
            "0:a?",
            "-vf",
            filter_value,
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-threads",
            "4",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output_file),
        ],
        cwd=output_dir,
    )

    if not output_file.exists():
        raise RuntimeError(f"FFmpeg failed to create {output_file.name}")

    if output_file.stat().st_size == 0:
        raise RuntimeError(f"Generated video is empty: {output_file.name}")

    report(
        f"Video created successfully: {output_file.name}",
        progress_callback,
    )

    return output_file
