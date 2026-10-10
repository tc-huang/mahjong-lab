"""The tray task's instruction, naming the target tile."""

from env.mahjong.faces import face


def instruction(face_id: str) -> str:
    """E.g. "Pick up the Two Dots tile and place it in the tray.": one
    sentence that varies only in the face's name, as the owner worded it."""
    return f"Pick up the {face(face_id).name} tile and place it in the tray."
