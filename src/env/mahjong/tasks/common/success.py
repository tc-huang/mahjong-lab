"""What judging every mahjong task shares, batched over environments."""

import torch

from env.mahjong.layout import Vec3


def face_corners(
    tile_pos: torch.Tensor, tile_rot: torch.Tensor, tile_size: Vec3
) -> torch.Tensor:
    """The four corners of each tile's face, (..., 4, 3), from the tiles'
    centers (..., 3) and rotations (..., 3, 3)."""
    w, h, t = (s / 2 for s in tile_size)
    local = tile_pos.new_tensor([[-w, -h, t], [w, -h, t], [w, h, t], [-w, h, t]])
    return tile_pos[..., None, :] + torch.einsum("...ij,kj->...ki", tile_rot, local)
