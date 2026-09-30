# hands-on-robot-learning

## Test locally with Docker (CPU, Newton)

Runs repository code inside the CPU-only Isaac Lab Newton image; no GPU or
Isaac Sim needed. See [docker/isaaclab-newton-cpu](docker/isaaclab-newton-cpu/README.md)
for details. Run every command from the repository root.

```sh
docker build -t isaaclab3-newton-cpu:develop \
  --build-arg ISAACLAB_REF=develop \
  --build-arg ISAACLAB_EXTRAS="--extra importers --extra tetrahedralization" \
  docker/isaaclab-newton-cpu
```

Run a repository script in the image. The repository is mounted read-only at
`/workspace`; replace the script path with your own. This example launches a
Warp kernel on the CPU:

```sh
docker run --rm --cpus 2 --memory 4g \
  -v "$PWD:/workspace:ro" -v isaaclab-cpu-cache:/root/.cache -w /workspace \
  isaaclab3-newton-cpu:develop \
  /opt/IsaacLab/.venv/bin/python docker/isaaclab-newton-cpu/warp_cpu_check.py
```

For a script that serves a viser viewer, publish the port and open
<http://localhost:8080>:

```sh
docker run --rm -it --cpus 2 --memory 4g -p 127.0.0.1:8080:8080 \
  -v "$PWD:/workspace:ro" -v isaaclab-cpu-cache:/root/.cache -w /workspace \
  isaaclab3-newton-cpu:develop \
  /opt/IsaacLab/.venv/bin/python path/to/your_script.py
```

Notes:

- The image ships Python 3.12, while `pyproject.toml` requires `>=3.13`;
  results apply to the image runtime only.
- The first run compiles Warp kernels for up to two minutes; the
  `isaaclab-cpu-cache` volume keeps them for later runs.

## Test on cloud GPUs with SkyPilot

Launches on vast.ai or RunPod, whichever is cheapest, capped at $1/hour.
Clusters tear down after they go idle. Run every command from the repository
root.

Set up SkyPilot once:

```sh
uv sync
source .venv/bin/activate
sky check vast runpod
```

Run the unit tests locally before launching:

```sh
uv run pytest
```

### Train an experiment

`EXP` selects `conf/experiment/<EXP>.yaml`. `.env` must define
`WANDB_API_KEY`. See [skypilot/README.md](skypilot/README.md) and
[conf/experiment/README.md](conf/experiment/README.md).

```sh
sky launch --secret-file .env --env EXP=E001-R001 -r skypilot/train.yaml
```

### Run your own code on a dev cluster

`skypilot/dev.yaml` provisions a GPU box, syncs the repository, and runs
`uv sync`, but runs nothing else. It tears down after 30 idle minutes; an open
SSH session counts as activity.

```sh
sky launch -c dev skypilot/dev.yaml
sky exec dev -- uv run python path/to/your_script.py
```

Each `sky exec` re-syncs the working tree first. The sync never deletes remote
files, so remove stale outputs by hand. Other useful commands:

```sh
ssh dev           # interactive shell; the code is in ~/sky_workdir
sky status        # list clusters
sky down dev      # tear down now
```
