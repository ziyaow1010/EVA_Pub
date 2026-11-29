"""Loaded at interpreter start (scripts/slurm/job.sbatch puts this directory on PYTHONPATH).
robosuite always opens /tmp/robosuite.log; on shared nodes another user's copy makes the import fail. Redirect it to
a per-user file. Only the debug log's path changes; nothing in the simulation does."""
import getpass
import logging

_init = logging.FileHandler.__init__


def _per_user(self, filename, *a, **k):
    if str(filename) == "/tmp/robosuite.log":
        filename = f"/tmp/robosuite_{getpass.getuser()}.log"
    _init(self, filename, *a, **k)


logging.FileHandler.__init__ = _per_user
