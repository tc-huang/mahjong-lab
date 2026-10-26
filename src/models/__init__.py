"""What LeRobot's own VLA policies are given; no policy of our own.

split_camera shows pi0.5 a camera as overlapping crops; openpi_processors
formats its prompt and augments images as openpi does; policy_view writes
frames as pi0, pi0.5 or SmolVLA receive them, to check a camera layout by
eye. A saved pipeline loads openpi_processors' steps by class path,
models.openpi_processors.*, so published checkpoints need this module where
it is: do not rename or move it.
"""
