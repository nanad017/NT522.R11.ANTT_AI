"""Serialize Kaggle kernel pushes across local projects: per account and across all accounts.

An account waits 10 min after its previous push. The shared interval is 1 min,
except between two verified CPU pushes under different accounts, which wait 10 s.
Accounts listed in ~/.kaggle/kernel-push-locks/paused-accounts.txt (one username per line, # comments) are refused:
the owner paused new pushes there; kernels already running finish and are collected as usual.
"""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

PUSH_INTERVAL_SECONDS = 600
GLOBAL_INTERVAL_SECONDS = 60
CPU_INTERVAL_SECONDS = 10
PAUSED = Path.home() / ".kaggle" / "kernel-push-locks" / "paused-accounts.txt"


def paused_accounts():
    try:
        lines = PAUSED.read_text().splitlines()
    except FileNotFoundError:
        return set()
    return {x.split("#")[0].strip().lower() for x in lines} - {""}


def _boot_id():
    """One token that changes at every boot: Linux boot_id, otherwise the macOS boot time."""
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except FileNotFoundError:
        reply = subprocess.run(["sysctl", "-n", "kern.boottime"], capture_output=True, text=True, check=True)
        return "boot-" + re.search(r"sec = (\d+)", reply.stdout)[1]


def _save(path, state):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(state)
            stream.flush()
            os.fsync(stream.fileno())
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def push_slot(account, *, is_cpu=False):
    if not isinstance(account, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", account):
        raise ValueError("A verified Kaggle username is required for a kernel push")
    account = account.lower()
    if account in paused_accounts():
        raise ValueError(f"Kaggle pushes for {account} are paused by the owner ({PAUSED})")
    directory = Path.home() / ".kaggle" / "kernel-push-locks"
    directory.mkdir(parents=True, mode=0o700, exist_ok=True)
    boot = _boot_id()
    state = directory / f"{account}.state"
    with (directory / f"{account}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            previous_boot, phase, timestamp = state.read_text().split()
        except FileNotFoundError:
            delay = 0
        else:
            # An interrupted push has no completion time; a reboot falls back to the state file mtime.
            delay = PUSH_INTERVAL_SECONDS - _elapsed(state, previous_boot, phase, timestamp, boot)
        if delay > 0:
            print(f"Kaggle push for {account} waits {delay:.1f}s", file=sys.stderr, flush=True)
            time.sleep(delay)
        with _global_slot(directory, boot, account, is_cpu):
            _save(state, f"{boot} started {time.monotonic()}\n")
            try:
                yield
            finally:
                _save(state, f"{boot} finished {time.monotonic()}\n")


def _elapsed(state, previous_boot, phase, timestamp, boot):
    """Seconds since the previous push finished; 0 when unknown (an interrupted push waits the full interval).
    Same boot: the monotonic stamp. Earlier boot (or a stamp ahead of this clock): the state file's wall-clock mtime."""
    if phase != "finished":
        return 0.0
    elapsed = time.monotonic() - float(timestamp)
    if previous_boot != boot or elapsed < 0:
        elapsed = time.time() - state.stat().st_mtime
    return max(elapsed, 0.0)


def _wait(state, boot, previous_push, account, is_cpu):
    try:
        previous_boot, phase, timestamp = state.read_text().split()
    except FileNotFoundError:
        return
    interval = GLOBAL_INTERVAL_SECONDS
    if is_cpu and phase == "finished":
        try:
            kind, previous_account, metadata_boot, metadata_timestamp = previous_push.read_text().split()
        except (OSError, ValueError):
            pass
        else:
            if (kind == "cpu" and previous_account != account
                    and (metadata_boot, metadata_timestamp) == (previous_boot, timestamp)):
                interval = CPU_INTERVAL_SECONDS
    delay = interval - _elapsed(state, previous_boot, phase, timestamp, boot)
    if delay > 0:
        print(f"Kaggle push (any account) waits {delay:.1f}s", file=sys.stderr, flush=True)
        time.sleep(delay)


@contextmanager
def _global_slot(directory, boot, account, is_cpu):
    """Serialize all pushes and record the accelerator beside the compatible state file."""
    state = directory / "_all-accounts.state"
    previous_push = directory / "_all-accounts.accelerator"
    with (directory / "_all-accounts.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _wait(state, boot, previous_push, account, is_cpu)
        _save(state, f"{boot} started {time.monotonic()}\n")
        try:
            yield
        finally:
            timestamp = time.monotonic()
            kind = "cpu" if is_cpu else "other"
            _save(previous_push, f"{kind} {account} {boot} {timestamp}\n")
            _save(state, f"{boot} finished {timestamp}\n")


def _is_cpu_push(args, kwargs):
    folder = kwargs.get("folder", args[0] if args else None)
    accelerator = kwargs.get("acc", args[2] if len(args) > 2 else None)
    if folder is None or accelerator:
        return False
    try:
        metadata = json.loads((Path(folder) / "kernel-metadata.json").read_text())
    except (OSError, ValueError):
        return False
    return (isinstance(metadata, dict) and not metadata.get("machine_shape")
            and metadata.get("enable_gpu") in (False, "false")
            and metadata.get("enable_tpu") in (False, "false"))


def guarded_push(account, api, *args, **kwargs):
    with push_slot(account, is_cpu=_is_cpu_push(args, kwargs)):
        return api.kernels_push(*args, **kwargs)


def guard_cli(api, expected_account=None):
    """Wrap the CLI's push method after the CLI authenticates its API instance."""
    original = api.kernels_push

    def push(*args, **kwargs):
        account = api.get_config_value(api.CONFIG_NAME_USER)
        if expected_account and (
            not account or account.lower() != expected_account.lower()
        ):
            raise RuntimeError("Authenticated Kaggle account differs from the selected account")
        with push_slot(account, is_cpu=_is_cpu_push(args, kwargs)):
            return original(*args, **kwargs)

    api.kernels_push = push


def _install_registry():
    """Record every kernels_push of this process in the machine-wide kernel registry (kernel_registry.py)."""
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except Exception:  # noqa: BLE001 - kaggle not installed in this interpreter
        return
    if getattr(KaggleApi.kernels_push, "_registry", False):
        return
    import importlib.util
    spec = importlib.util.spec_from_file_location("kernel_registry", Path(__file__).with_name("kernel_registry.py"))
    registry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(registry)
    original = KaggleApi.kernels_push

    def kernels_push(self, folder, timeout=None, acc=None, no_run=False):
        try:
            reply = original(self, folder, timeout=timeout, acc=acc, no_run=no_run)
        except BaseException as error:
            code = getattr(getattr(error, "response", None), "status_code", None)
            registry.record_push(folder, acc, error=f"{type(error).__name__} {code or ''}".strip())
            raise
        registry.record_push(folder, acc, reply=reply)
        return reply

    kernels_push._registry = True
    KaggleApi.kernels_push = kernels_push


_install_registry()
