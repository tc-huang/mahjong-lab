"""The reach task's instruction, naming the target tile."""

from env.mahjong.faces import face


def instruction(face_id: str) -> str:
    """E.g. "Point at the Two Dots tile.": one sentence that varies only in the
    face's name, short of SmolVLA's 48-token limit."""
    return f"Point at the {face(face_id).name} tile."
