from math import hypot


def _segment_length_cm(start, end, cm_per_pixel):
    return hypot(end[0] - start[0], end[1] - start[1]) * cm_per_pixel


def shoulder_width(left_shoulder, right_shoulder, cm_per_pixel):
    return _segment_length_cm(left_shoulder, right_shoulder, cm_per_pixel)


def left_sleeve_length(left_shoulder, left_elbow, left_wrist, cm_per_pixel):
    return (
        _segment_length_cm(left_shoulder, left_elbow, cm_per_pixel)
        + _segment_length_cm(left_elbow, left_wrist, cm_per_pixel)
    )


def right_sleeve_length(right_shoulder, right_elbow, right_wrist, cm_per_pixel):
    return (
        _segment_length_cm(right_shoulder, right_elbow, cm_per_pixel)
        + _segment_length_cm(right_elbow, right_wrist, cm_per_pixel)
    )


def torso_length(
    left_shoulder,
    right_shoulder,
    left_hip,
    right_hip,
    cm_per_pixel,
):
    shoulder_midpoint = (
        (left_shoulder[0] + right_shoulder[0]) / 2,
        (left_shoulder[1] + right_shoulder[1]) / 2,
    )
    hip_midpoint = (
        (left_hip[0] + right_hip[0]) / 2,
        (left_hip[1] + right_hip[1]) / 2,
    )
    return _segment_length_cm(shoulder_midpoint, hip_midpoint, cm_per_pixel)


def left_outseam(left_hip, left_knee, left_ankle, cm_per_pixel):
    return (
        _segment_length_cm(left_hip, left_knee, cm_per_pixel)
        + _segment_length_cm(left_knee, left_ankle, cm_per_pixel)
    )
