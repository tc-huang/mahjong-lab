"""The stand task's instruction, naming the target tile."""

from mahjong_lab.faces import face


def instruction(face_id: str) -> str:
    """E.g. "Stand the Two Dots tile up.": one sentence that varies only in
    the face's name, as the tray task's."""
    return f"Stand the {face(face_id).name} tile up."
