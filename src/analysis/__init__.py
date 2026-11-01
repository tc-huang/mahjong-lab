"""Offline analysis of trained policies, of their evaluations and of the
engines' renders: whether a policy reads its instruction (instruction_probe),
how closely it replays its training data by phase (grasp_probe), whether
pi0.5's vision encoder tells the faces apart (face_probe), a reach
evaluation's summary (reach_eval_summary), how far a tray evaluation's
episodes got (analyze_tray), and how two engines' captures of the same scenes
differ (compare_renders). Each runs as python -m analysis.<name>."""
