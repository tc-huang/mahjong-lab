"""What cloud/vast/vast.py runs, one concern a module:

    store    an instance's state on this machine
    api      vast.ai's REST API
    offers   which offers pass the filters, and renting one
    package  what goes to the host: the code, the task's scripts, its secrets
    host     ssh, and bringing a rented instance up
    launch   launch: the steps above in order
    follow   staying with a run until it ends

The guide is cloud/README.md.
"""

import sys
from pathlib import Path

# hub_repos lives with the jobs, which run it on their own too.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "jobs"))
