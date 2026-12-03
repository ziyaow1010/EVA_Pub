"""SIGTERM / SIGHUP from a parent (Claude Code's Esc or timeout, a closed terminal) end `spar-real` the same way
Ctrl-C does, so the KeyboardInterrupt paths stop the arm."""
import os
import signal
import time

import pytest

from spar_real import cli


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGHUP])
def test_parent_signal_is_handled_like_ctrl_c(monkeypatch, capsys, sig):
    seen = {}

    def command(a):
        try:
            os.kill(os.getpid(), sig)
            time.sleep(5)  # interrupted by the handler long before this ends
        except KeyboardInterrupt:
            seen["interrupted"] = True  # what runner.run_instruction catches to call backend.stop()
            raise
        return 0

    monkeypatch.setattr(cli, "_cmd_cameras", command)
    old = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGHUP)}
    try:
        t0 = time.monotonic()
        assert cli.main(["cameras"]) == 130
        assert time.monotonic() - t0 < 2
    finally:
        for s, h in old.items():
            signal.signal(s, h)
    assert seen.get("interrupted")
    assert "the arm was told to stop" in capsys.readouterr().err
