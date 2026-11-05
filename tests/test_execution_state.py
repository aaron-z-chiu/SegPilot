import subprocess
import sys

from scripts.execution_state import fresh_activity
from scripts.research_runner import RunLock


def test_exclusive_runner_lock_is_enforced_between_processes_and_released():
    identity="test_exclusive_runner_lock"
    code="from scripts.research_runner import RunLock\ntry:\n with RunLock('test_exclusive_runner_lock'): raise SystemExit(7)\nexcept RuntimeError:\n print('duplicate rejected')"
    with RunLock(identity):
        result=subprocess.run([sys.executable,"-c",code],capture_output=True,text=True)
        assert result.returncode == 0 and "duplicate rejected" in result.stdout
    with RunLock(identity): pass


def test_polling_time_does_not_renew_a_worker_lease():
    assert not fresh_activity({"status":"running"},"2099-01-01T00:00:00+00:00")
