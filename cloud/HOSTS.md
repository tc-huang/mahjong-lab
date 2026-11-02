# Hosts

English | [繁體中文](HOSTS_zh_hant.md)

What vast.ai's hosts did, and what the [jobs](README.md) took. The launcher's checks come from here.

## Choosing hosts

- **GPU**: Isaac Sim renders on RT cores (A40, L40, RTX 4090, RTX 5090, the RTX PRO line; not A100 or H100), with a driver of 580.95 or later.
- **Offer ids change**: some hosts renumber their offer every minute, so rent by machine id (`--machine`), whose offer is looked up just before renting.
- **Hosts that never start**: the GPU not attached to the container (`failed to inject CDI devices`, the instance stuck at created), or ssh refusing the key. Read `status_msg`, and destroy such an instance at once rather than waiting out `BOOT_MINUTES` (30). On 2026-10-23 three hosts refused ssh for 12 to 20 minutes and one showed no status for 20, where those that started answered within a minute; `launch` now destroys these itself ([Safeguards](README.md#safeguards)).
- **Network**: the code goes up, and the model and Isaac Sim come down. A slow host is destroyed by `--min-down-mbps`: one fetched setup's packages at 1 MB/s, and an offer's listed bandwidth was no guide. An upload here of about 1 MB/s makes the code's upload take minutes.

### Environments at once

`ENVS` sets how many run at once, for an evaluation and for DAgger's collection alike: a multiple of 7, as many per face, with the episodes a multiple of it. Measured on 2026-10-17 during DAgger's collection:

| GPU (memory)                            | Environments | GPU memory | Steps a second | Episodes a minute |
| --------------------------------------- | ------------ | ---------- | -------------- | ----------------- |
| RTX PRO 6000 WS (96 GB)                 | 14           | 30.3 GB    | 3.7            | about 3.5         |
| RTX PRO 6000 WS (96 GB)                 | 28           | 37.8 GB    | 2.5            | about 5.1         |
| A40, RTX 6000 Ada, RTX PRO 5000 (48 GB) | 14           | not read   | 1.5 to 3.2     | about 1.6 to 3.5  |

**Collect for long with 14.** 28 did not hold: in the sixth batch, about 140 episodes and 25 minutes in, Isaac Sim's Kit crashed (its crash reporter wrote a CUDA dump) and lerobot-eval ended with it. 14 have run to the end on an A40, an RTX 6000 Ada, an RTX PRO 5000 and an RTX PRO 6000.

The RTX PRO 6000 host had a 24-core Core Ultra 9 285K. 28 environments take about 7.5 GB more than 14 (about 0.54 GB each, the rest, about 23 GB, pi0.5 and Isaac Sim), so 96 GB would hold over 100 by memory, untried. The GPU's utilization swings from 1 to 100% at either count: simulation, rendering and inference take turns, so the CPU and that sequence bound it, and twice the environments run about 1.45 times as fast.

### CPU quota under the cores the container sees

A host can show the container all its cores and cap it at a few of them. OpenMP sizes its thread pool by the cores it sees, and its idle threads spin through the quota, leaving the threads with the work a fraction of a core. `launch` prints the cores seen and the quota once ssh answers, and `cloud/jobs/run_lab.sh` sets `OMP_NUM_THREADS=4` unless told otherwise. To check by hand, read `nproc` against `/sys/fs/cgroup/cpu.max` (cgroup v1: `cpu/cpu.cfs_quota_us` over `cpu/cpu.cfs_period_us`), and `nr_throttled` in `cpu.stat` climbing with `nr_periods`.

Seen on 2026-10-23 recording StandRack7TwosFaces on an RTX 4090 host (The Netherlands, AMD EPYC 7742): 255 cores shown, a quota of 30.6, each recording process 625 threads, the container throttled in every period, each process's main thread on about a quarter of a core. `--env OMP_NUM_THREADS=4` brought each process to 362 threads, the throttling to none and the main thread to a whole core. The acceptance, without cameras, ran at its usual pace, 76 minutes.

| A chunk of 25 episodes | Throttled        | With `OMP_NUM_THREADS=4` | StandRack1RedFaces, for comparison |
| ---------------------- | ---------------- | ------------------------ | ---------------------------------- |
| Kit's start            | 425 to 476 s     |                          | 16 to 22 s                         |
| Planning               | 2,170 to 2,683 s | 856 to 958 s             | 884 to 1,018 s                     |
| Stepping               | 3,972 to 4,067 s | 293 to 316 s             | 277 to 392 s                       |
| In all                 | about 1 h 55 min |                          | about 23 min                       |

## Time and cost

October 2026 runs on community hosts; prices differ by host. `launch` prints the cost ceiling of `--max-hours` before renting.

| Job        | Size                                                   | Time                                                                                                         | Cost                                                                                     |
| ---------- | ------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------- |
| Acceptance | StandRack, the default 128 episodes (`isaacsim_physx`) | about 76 minutes                                                                                             | not recorded on its own; nor was any other task's                                        |
| Recording  | 1,000 episodes (RTX 4090, 3 workers × 16 environments) | tray measured: 2.1 hours of recording, 2.5 from renting to the end (a Xeon E5-2695 v4 host, `ovphysx`); the others are still the bench's estimates: Reach about 0.4 hours, Rack 0.8, Stand 2.3, StandRack 3.2, which the tray's result says to read as optimistic | tray measured about $1.2 (host $0.459 an hour); the others are estimates at $0.74 an hour: about $0.3, 0.6, 1.7, 2.4 |
| Training   | pi0.5, 30K steps (RTX PRO 6000, 96 GB)                 | about 6 hours                                                                                                | about $9                                                                                 |
| Evaluation | tray, 84 episodes                                      | 15 to 25 minutes from renting to the first episode, then 20 minutes on an RTX PRO 5000 or about 40 on an A40 | $0.6 to $0.9                                                                             |

The recording speeds are in the [measurements](../experiments/mahjong/v1_ovphysx_record_bench_zh_hant.md) (the tray's one is corrected by [its measured run](../experiments/mahjong/v1_tray07_twos_record_vast_ovphysx_zh_hant.md): 450 to 550 episodes an hour, not 1,400), the training in the [tray pi0.5 record](../experiments/mahjong/v1_pi05_tray07_twos_vary_nodr_zh_hant.md). An evaluation's results, mostly traces, come to about 320 MB, and copying them home bills the instance meanwhile.

### Run log

- **2026-10-16**: pi0.5 with front_cam split from `pi05_base`, 30,000 steps on a community RTX PRO 6000 (South Korea), $1.399 an hour, batch 12, 1.47 steps a second, 5 h 57 min for about $8.9, the checkpoints pushed with a token that can write only their repo; about $1.4 more on three hosts that did not start or were too slow. The same day, evaluations on community hosts: an RTX PRO 5000 (Canada) about $0.83 with two fixes rerun, an A40 (UK) about $0.93 with one run stopped midway. See [the experiment](../experiments/mahjong/v1_pi05_tray07_twos_split_vast_zh_hant.md).
- **2026-10-13**: pi0.5 with state noise, on an RTX PRO 6000 Server (Texas), $1.736 an hour plus $0.08 of disk, 5,000 steps in 55 minutes, about $2.7 with the boot and two problems. See [the experiment](../experiments/mahjong/v1_pi05_tray07_twos_dart_zh_hant.md).
