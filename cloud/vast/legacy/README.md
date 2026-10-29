# vast legacy

English | [繁體中文](README_zh_hant.md)

The scripts the jobs of [`cloud/jobs`](../../jobs/README.md) and
[`cloud/vast/community.sh`](../README.md) took the place of, kept for what
they record and for the experiment records that name them. They are not
run from here: their paths inside still name `cloud/vast/`. To run one as
a record does, check out `784997e`, the last commit with them in
`cloud/vast/`.

| Script           | What it did                                                        | Taken over by                                                       |
| ---------------- | ------------------------------------------------------------------ | ------------------------------------------------------------------- |
| `record_tray.sh` | a recording's acceptance, recording, checks and push, on vast.ai   | `cloud/jobs/accept.yaml`, then `cloud/jobs/record.yaml`             |
| `eval_tray.sh`   | ran a host script on a community host and brought its results home | `cloud/vast/community.sh`, which runs any job or `lab.yaml`'s `CMD` |
| `eval_tray.py`   | evaluated a tray model from the Hub                                | `cloud/jobs/eval.yaml`, for any task                                |
| `accept_tray.py` | the tray policy's acceptance in two configs                        | `cloud/jobs/accept.yaml`, one config a run                          |
| `accept_rack.py` | the stand and rack policies' acceptance, traced or run twice       | `cloud/jobs/accept.yaml` with `ACCEPT_ARGS`, run as often as asked  |
| `dagger_tray.py` | simulated DAgger on the tray task                                  | `cloud/jobs/dagger.yaml`                                            |

What they had learned went with them into the jobs: the OpenMP pools sized
by the cores seen (`run_lab.sh`), the PhysX warnings filtered out, the
acceptance's 128 episodes passing with 125 and none pushing a tile, the
flags each `run_*` tool takes, the resume from the Hub and the push of what
a failed recording finished (`record.py`), the page cache kept clear of the
weights and ACT's missing `compile_model` (`policy_checkpoint.py`,
`eval.py`), DAgger's seed apart from the recordings', and, in
`community.sh`, renting by machine as hosts renumber their offers, the
gated tokenizer from this machine's cache, the polling of `DONE`, the copy
tried again and its file count checked. Two notes moved to the docs: the
old accept scripts' `EPISODES` was a total split over the environments,
the accept job's is each environment's; and a StandRack acceptance takes
about 76 minutes.
