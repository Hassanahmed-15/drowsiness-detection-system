"""Interface adapters between the subgroup modules.

The modules were built to separate, slightly different contracts. These
functions translate field names and layouts only; they make no decisions.

    SG1 V1 record  {frame_id, timestamp_ms, face: {...}}
        -> SG2 input: one flat block (SG2 reads face_valid/eye points at the top level)
        -> SG3 input: process() arguments; HeadPose built from SG1's head_pose
    SG2 sg2-v1 record + SG3 mouth block
        -> SG4 flat input {face_detected, eyes_valid, eyes_closed, mouth_valid, yawn_prob, ...}
    SG4 output -> SG5 input: identical field names, no adapter needed
"""
from sg3 import HeadPose


def sg2_input(sg1_record):
    """SG1 nests the face block; SG2 expects it flat with frame_id/timestamp_ms.

    Passing the nested record directly makes SG2 return ``unknown`` on every
    frame without raising, because it reads ``face_valid`` at the top level.
    """
    block = dict(sg1_record["face"])
    block["frame_id"] = sg1_record["frame_id"]
    block["timestamp_ms"] = sg1_record["timestamp_ms"]
    return block


def sg3_head_pose(sg1_head_pose):
    """SG1 {yaw_deg, pitch_deg, roll_deg} -> SG3 HeadPose (sign handled by SG3Config.pitch_down_sign)."""
    if sg1_head_pose is None:
        return None
    return HeadPose(pitch=float(sg1_head_pose["pitch_deg"]), yaw=float(sg1_head_pose["yaw_deg"]),
                    roll=float(sg1_head_pose["roll_deg"]))


def sg4_input(sg1_record, sg2_record, sg3_block):
    """SG2 names (eye_valid / eye_state) and SG3's block -> SG4's flat input fields."""
    face = sg1_record["face"]
    eye_valid = bool(sg2_record["eye_valid"])
    return {
        "frame_id": int(sg1_record["frame_id"]),
        "timestamp_ms": int(sg1_record["timestamp_ms"]),
        "face_detected": bool(face["face_detected"]),
        "left_open_prob": None,
        "right_open_prob": None,
        "ear_left": sg2_record["left_ear"],
        "ear_right": sg2_record["right_ear"],
        "eyes_closed": (sg2_record["eye_state"] == "closed") if eye_valid else None,
        "eyes_valid": eye_valid,
        "yawn_prob": sg3_block["yawn_prob"],
        "cue_flags": sg3_block["cue_flags"],
        "mouth_valid": bool(sg3_block["mouth_valid"]),
    }
