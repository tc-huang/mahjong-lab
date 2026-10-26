"""Evaluating LeRobot checkpoints on VLABench: openpi_server serves one over
openpi's websocket protocol to the authors' eval.py, and open_loop checks it
on training episodes through the same Policy. The processor steps such
checkpoints load stay in models.openpi_processors, whose class path they
record."""
