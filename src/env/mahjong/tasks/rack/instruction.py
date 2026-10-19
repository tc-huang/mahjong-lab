"""The rack tasks' instruction, naming the target tile."""

from env.mahjong.faces import face


def instruction(face_id: str) -> str:
    """E.g. "Put the Two Dots tile in the rack.": one sentence that varies
    only in the face's name, as the tray task's, for StandRack and Rack
    alike. Standing the tile up is how the arm gets it in, not the goal,
    and a Rack task starts with it standing."""
    return f"Put the {face(face_id).name} tile in the rack."
