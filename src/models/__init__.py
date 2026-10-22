"""Processor steps around LeRobot's own pi0.5 (PI05); no policy of our own.

split_camera shows it a camera as overlapping crops; openpi_processors
formats the prompt and augments images as openpi does. A saved pipeline
loads openpi_processors' steps by class path, models.openpi_processors.*,
so published checkpoints need this module where it is: do not rename or
move it.
"""
