"""Offline push chain: kaggle_as -> guarded_cli -> push_guard -> registry, with a fake kaggle package."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).parents[1] / ".agents/skills/apkdetect-kaggle-push/scripts"
FAKE_API = '''
class Reply:
    version_number, error, ref = 1, None, None
class KaggleApi:
    CONFIG_NAME_USER = "username"
    def get_config_value(self, name): return "alice"
    def kernels_push(self, folder, timeout=None, acc=None, no_run=False): return Reply()
'''
FAKE_CLI = '''
import sys
from kaggle.api.kaggle_api_extended import KaggleApi
api = KaggleApi()
def main():
    assert sys.argv[1:4] == ["kernels", "push", "-p"], sys.argv
    print("version", api.kernels_push(sys.argv[4]).version_number)
'''


@pytest.fixture
def host(tmp_path):
    """A machine with the skill copied elsewhere, one token and a fake kaggle package."""
    skill = tmp_path / "other place/scripts"
    shutil.copytree(SCRIPTS, skill, ignore=shutil.ignore_patterns("__pycache__"))
    package = tmp_path / "fake/kaggle/api"
    package.mkdir(parents=True)
    (package.parent / "__init__.py").touch()
    (package / "__init__.py").touch()
    (package / "kaggle_api_extended.py").write_text(FAKE_API)
    (package.parent / "cli.py").write_text(FAKE_CLI)
    accounts = tmp_path / "home/.kaggle/accounts"
    accounts.mkdir(parents=True)
    for user in ("alice", "bob"):
        (accounts / f"{user}.mcp-token").write_text("FAKE")
    kernel = tmp_path / "kernel"
    kernel.mkdir()
    (kernel / "kernel-metadata.json").write_text(
        json.dumps({"id": "alice/amber-harbor", "title": "Amber Harbor", "enable_gpu": True})
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("KAGGLE")}
    env |= {"HOME": str(tmp_path / "home"), "PATH": f"{Path(sys.executable).parent}:/usr/bin:/bin",
            "PYTHONPATH": str(tmp_path / "fake"), "KAGGLE_KERNEL_TAG": "apkdetect:test"}

    def run(script, *args, timeout=60):
        runner = "bash" if script.endswith(".sh") else sys.executable
        return subprocess.run([runner, str(skill / script), *args], env=env, cwd=tmp_path,
                              capture_output=True, text=True, timeout=timeout)

    run.kernel, run.home = str(kernel), tmp_path / "home/.kaggle"
    return run


def test_push_is_guarded_and_recorded(host):
    reply = host("kaggle.sh", "push", "alice", host.kernel)
    assert reply.returncode == 0, reply.stderr
    assert "version 1" in reply.stdout
    assert " finished " in (host.home / "kernel-push-locks/alice.state").read_text()
    row = host("kernel_registry.py", "active", "--json")
    [kernel] = json.loads(row.stdout)
    assert (kernel["exact"], kernel["accelerator"], kernel["tag"]) == (
        "alice/amber-harbor/1", "gpu", "apkdetect:test")
    # A second push of the same account has to wait instead of going out.
    with pytest.raises(subprocess.TimeoutExpired):
        host("kaggle_as.py", "alice", "--", "kaggle", "kernels", "push", "-p", host.kernel, timeout=4)


def test_push_refuses_wrong_or_paused_account(host):
    wrong = host("kaggle_as.py", "bob", "--", "kaggle", "kernels", "push", "-p", host.kernel)
    assert wrong.returncode and "differs from the selected account" in wrong.stderr
    (host.home / "kernel-push-locks").mkdir(exist_ok=True)
    (host.home / "kernel-push-locks/paused-accounts.txt").write_text("alice  # owner\n")
    paused = host("kaggle_as.py", "alice", "--", "kaggle", "kernels", "push", "-p", host.kernel)
    assert paused.returncode and "paused" in paused.stderr
    assert not (host.home / "kernel-registry/events.jsonl").exists()


def test_collector_needs_an_artifact_root(host, tmp_path):
    assert "APKDETECT_ROOT" in host("collect_xai_v2.py").stderr
    unknown = host("collect_xai_v2.py", "--root", str(tmp_path), "nope")
    assert "not in kernel_refs.json" in unknown.stderr


def test_no_host_specific_paths():
    for path in SCRIPTS.glob("*.py"):
        text = path.read_text()
        assert not any(x in text for x in ("/home/", "/run/media/", "project/experiment")), path
