"""Face detection and smooth, time-varying crop tracking for vertical video."""

from math import ceil
from pathlib import Path

import cv2

from app.utils.helpers import report as _report

_face_cascade = None
_profile_face_cascade = None


def get_face_cascade():
    """Load OpenCV's bundled Haar face detector once."""
    global _face_cascade

    if _face_cascade is None:
        cascade_path = (
            Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        )
        if not cascade_path.is_file():
            raise FileNotFoundError(
                f"OpenCV face-detection model was not found: {cascade_path}"
            )

        cascade = cv2.CascadeClassifier(str(cascade_path))
        if cascade.empty():
            raise RuntimeError("OpenCV could not load its face-detection model.")

        _face_cascade = cascade

    return _face_cascade


def get_profile_face_cascade():
    """Load OpenCV's profile-face detector as a fallback for turned faces."""
    global _profile_face_cascade

    if _profile_face_cascade is None:
        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_profileface.xml"
        if cascade_path.is_file():
            cascade = cv2.CascadeClassifier(str(cascade_path))
            if not cascade.empty():
                _profile_face_cascade = cascade

    return _profile_face_cascade


def detect_face_crop_keyframes(video_path, clip, progress_callback=None):
    """Return time/crop-x keyframes for following a visible speaker.

    Crop x values are measured after scaling the source to cover 1080x1920.
    Detection runs throughout the clip; the returned keyframes are smoothed
    and can be interpolated by FFmpeg on every output frame.
    """
    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        _report(
            "OpenCV could not open the video; using centre crop.", progress_callback
        )
        return None

    try:
        frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = max(0.0, float(clip["end"]) - float(clip["start"]))

        if frame_width <= 0 or frame_height <= 0:
            _report(
                "Could not read video dimensions; using centre crop.", progress_callback
            )
            return None

        scale_factor = max(1080 / frame_width, 1920 / frame_height)
        scaled_width = max(1080, int(round(frame_width * scale_factor)))
        max_crop_x = max(0, scaled_width - 1080)

        if max_crop_x == 0:
            _report(
                "Source is already portrait; no horizontal crop needed.",
                progress_callback,
            )
            return [(0.0, 0)]

        cascade = get_face_cascade()

        # Sample twice per second (up to 90 samples for a 45-second Short).
        sample_count = min(90, max(2, int(ceil(duration / 0.5)) + 1))
        sample_times = [
            duration * index / (sample_count - 1) for index in range(sample_count)
        ]

        detected = []
        previous_face_centre = None
        smoothed_crop_x = None

        for relative_time in sample_times:
            absolute_time = float(clip["start"]) + relative_time
            capture.set(cv2.CAP_PROP_POS_MSEC, absolute_time * 1000)
            success, frame = capture.read()
            if not success or frame is None:
                continue

            detection_width = min(1280, frame.shape[1])
            resize_ratio = detection_width / frame.shape[1]
            detection_height = max(1, int(round(frame.shape[0] * resize_ratio)))
            small_frame = cv2.resize(
                frame,
                (detection_width, detection_height),
                interpolation=cv2.INTER_AREA,
            )
            gray = cv2.cvtColor(small_frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.equalizeHist(gray)

            faces = cascade.detectMultiScale(
                gray,
                scaleFactor=1.06,
                minNeighbors=4,
                minSize=(24, 24),
            )

            # If no frontal face is found, try profile detection. Check a
            # mirrored frame too because OpenCV's profile cascade is directional.
            if len(faces) == 0:
                profile_cascade = get_profile_face_cascade()
                if profile_cascade is not None:
                    faces = profile_cascade.detectMultiScale(
                        gray,
                        scaleFactor=1.06,
                        minNeighbors=3,
                        minSize=(24, 24),
                    )
                    if len(faces) == 0:
                        mirrored_faces = profile_cascade.detectMultiScale(
                            cv2.flip(gray, 1),
                            scaleFactor=1.06,
                            minNeighbors=3,
                            minSize=(24, 24),
                        )
                        faces = [
                            (gray.shape[1] - x - width, y, width, height)
                            for x, y, width, height in mirrored_faces
                        ]

            if len(faces) == 0:
                continue

            candidates = []
            for x, y, width, height in faces:
                centre_small = float(x) + float(width) / 2
                centre_original = centre_small / resize_ratio
                area = float(width * height)
                candidates.append((centre_original, area))

            if previous_face_centre is None:
                face_centre_original, _ = max(candidates, key=lambda item: item[1])
            else:
                # Prefer the face nearest the previous speaker position. A
                # small size preference helps when two faces are similarly close.
                face_centre_original, _ = min(
                    candidates,
                    key=lambda item: (
                        abs(item[0] - previous_face_centre) - 0.08 * (item[1] ** 0.5)
                    ),
                )

            previous_face_centre = face_centre_original
            desired_crop_x = int(round(face_centre_original * scale_factor - 1080 / 2))
            desired_crop_x = max(0, min(desired_crop_x, max_crop_x))

            # Exponential smoothing avoids sudden horizontal jumps.
            if smoothed_crop_x is None:
                smoothed_crop_x = float(desired_crop_x)
            else:
                smoothed_crop_x = (0.35 * desired_crop_x) + (0.65 * smoothed_crop_x)

            detected.append((relative_time, int(round(smoothed_crop_x))))

        if not detected:
            _report(
                "No face detected in this clip; using centre crop.", progress_callback
            )
            return None

        # Remove duplicate timestamps and ensure deterministic ordering.
        keyframes = []
        for sample_time, crop_x in detected:
            if keyframes and sample_time <= keyframes[-1][0]:
                keyframes[-1] = (sample_time, crop_x)
            else:
                keyframes.append((sample_time, crop_x))

        _report(
            f"Face tracking detected {len(keyframes)}/{sample_count} samples. "
            "Applying smooth automatic crop tracking.",
            progress_callback,
        )
        return keyframes

    except Exception as error:
        print(
            f"[AutoShorts] Face tracking failed; using centre crop: {error}",
            flush=True,
        )
        _report("Face tracking unavailable; using centre crop.", progress_callback)
        return None

    finally:
        capture.release()


def build_crop_x_expression(keyframes):
    """Build an FFmpeg crop-x expression that interpolates between keyframes."""
    if not keyframes:
        return None
    if len(keyframes) == 1:
        return str(int(keyframes[0][1]))

    # FFmpeg evaluates crop x for every output frame. Escaped commas keep the
    # nested if() functions inside this single crop-filter argument.
    first_time, first_x = keyframes[0]
    expression = str(int(keyframes[-1][1]))

    for index in range(len(keyframes) - 1, 0, -1):
        start_time, start_x = keyframes[index - 1]
        end_time, end_x = keyframes[index]
        span = max(0.000001, float(end_time) - float(start_time))
        interpolation = (
            f"{int(start_x)}+({int(end_x)}-{int(start_x)})*"
            f"(t-{float(start_time):.3f})/{span:.3f}"
        )
        expression = (
            f"if(lt(t\\,{float(end_time):.3f})\\,{interpolation}\\,{expression})"
        )

    # Hold the first detected position before its first keyframe.
    if first_time > 0:
        expression = (
            f"if(lt(t\\,{float(first_time):.3f})\\,{int(first_x)}\\,{expression})"
        )

    return expression


def detect_face_crop_x(video_path, clip, progress_callback=None):
    """Compatibility helper returning one representative crop position."""
    keyframes = detect_face_crop_keyframes(video_path, clip, progress_callback)
    if not keyframes:
        return None
    values = sorted(crop_x for _, crop_x in keyframes)
    return values[len(values) // 2]


def build_zoom_keyframes(segments, clip, max_zoom=1.12):
    """Generate smooth zoom keyframes from important dialogue."""

    clip_start = float(clip["start"])
    clip_end = float(clip["end"])
    duration = clip_end - clip_start

    if duration <= 0:
        return [(0.0, 1.0)]

    emphasis_words = {
        "wow",
        "what",
        "why",
        "wait",
        "look",
        "oh",
        "impossible",
        "never",
        "finally",
        "secret",
        "revealed",
        "surprise",
        "danger",
        "win",
        "lost",
        "amazing",
        "crazy",
        "seriously",
        "incredible",
        "unbelievable",
        "destroyed",
        "eliminated",
        "caught",
        "found",
        "saved",
    }

    moments = []

    for segment in segments or []:
        try:
            start = max(clip_start, float(segment["start"]))
            end = min(clip_end, float(segment["end"]))
            text = str(segment.get("text", "")).lower()
        except (KeyError, TypeError, ValueError):
            continue

        if end <= start:
            continue

        words = {word.strip(".,!?;:\"'()[]{}") for word in text.split()}

        matches = words.intersection(emphasis_words)

        # Ignore ordinary dialogue without an emphasis signal.
        if not matches:
            continue

        # Stronger emphasis produces a slightly stronger zoom.
        strength = min(len(matches), 3)
        zoom = min(max_zoom, 1.06 + strength * 0.02)

        relative_start = max(0.0, start - clip_start)
        relative_end = min(duration, end - clip_start)
        midpoint = (relative_start + relative_end) / 2

        zoom_start = max(0.0, relative_start - 0.4)
        zoom_end = min(duration, relative_end + 0.5)

        moments.append((zoom_start, midpoint, zoom, zoom_end))

    if not moments:
        return [(0.0, 1.0), (duration, 1.0)]

    points = [(0.0, 1.0)]

    for zoom_start, midpoint, zoom, zoom_end in moments:
        points.extend(
            [
                (zoom_start, 1.0),
                (midpoint, zoom),
                (zoom_end, 1.0),
            ]
        )

    points.append((duration, 1.0))
    points.sort(key=lambda item: item[0])

    # Merge nearby timestamps to avoid duplicate keyframes.
    keyframes = []

    for timestamp, zoom in points:
        if keyframes and abs(timestamp - keyframes[-1][0]) < 0.05:
            keyframes[-1] = (
                timestamp,
                max(zoom, keyframes[-1][1]),
            )
        else:
            keyframes.append((timestamp, zoom))

    return keyframes


def build_zoom_expression(keyframes):
    """Build a time-based FFmpeg expression for smooth zoom transitions."""

    if not keyframes:
        return "1"

    if len(keyframes) == 1:
        return f"{float(keyframes[0][1]):.4f}"

    first_time, first_zoom = keyframes[0]
    expression = f"{float(keyframes[-1][1]):.4f}"

    for index in range(len(keyframes) - 1, 0, -1):
        start_time, start_zoom = keyframes[index - 1]
        end_time, end_zoom = keyframes[index]

        span = max(0.000001, float(end_time) - float(start_time))

        interpolation = (
            f"{float(start_zoom):.4f}+"
            f"({float(end_zoom):.4f}-{float(start_zoom):.4f})*"
            f"(t-{float(start_time):.3f})/{span:.3f}"
        )

        expression = (
            f"if(lt(t\\,{float(end_time):.3f})\\," f"{interpolation}\\,{expression})"
        )

    if first_time > 0:
        expression = (
            f"if(lt(t\\,{float(first_time):.3f})\\,"
            f"{float(first_zoom):.4f}\\,{expression})"
        )

    return expression
