"""Offline analysis of trained policies and of their evaluations: whether a
policy reads its instruction (instruction_probe), how closely it replays its
training data by phase (grasp_probe) or holds still (hold_probe), whether
pi0.5's vision encoder tells the faces apart (face_probe), a reach
evaluation's summary (reach_eval_summary), and how far a tray evaluation's
episodes got (analyze_tray). Each runs as python -m analysis.<name>."""
