#!/usr/bin/env python
"""Machine-wide Kaggle kernel registry: one append-only record of every push and status seen on this host.

Every push that goes through push_guard.py is recorded automatically (exact owner/slug/version, accelerator,
project, calling script, tag). Read it before choosing an account or collecting:

    kernel_registry.py active  [--owner U ...] [--kind gpu|cpu|all] [--refresh] [--max-age 900]
    kernel_registry.py slots   [--owner U ...] [--refresh] [--quota quota.json]
    kernel_registry.py show    <owner/slug[/version] | slug>
    kernel_registry.py note    <owner/slug/version> --collector NAME [--purpose TEXT]
    kernel_registry.py backfill --owner U ... [--scan DIR ...]     # adopt kernels pushed before the registry
    kernel_registry.py status  <owner/slug/version> ...             # refresh named refs only

--refresh asks Kaggle only for refs that are still open (not terminal) and whose last status is older than
--max-age, one call per second per owner, owners one at a time, and stops an owner after 3 consecutive 404/429
answers (a throttled API answers 404 for every kernel). An unanswered ref stays QUERY_ERROR: unknown, never free.
Storage: ~/.kaggle/kernel-registry/events.jsonl (override with KAGGLE_KERNEL_REGISTRY). No credentials are stored.
"""
import argparse
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

HOME = Path(os.environ.get("KAGGLE_KERNEL_REGISTRY", Path.home() / ".kaggle" / "kernel-registry"))
EVENTS = HOME / "events.jsonl"
KAGGLE_AS = Path(os.environ.get("KAGGLE_AS", Path(__file__).resolve().with_name("kaggle_as.py")))
ACTIVE = {"QUEUED", "RUNNING", "NEW_SCRIPT", "CANCEL_REQUESTED"}
TERMINAL = {"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCELLED"}
GPU_SLOTS = 2          # Kaggle batch GPU session limit per account
OPEN_HOURS = 72        # a push older than this with no terminal status is listed as STALE, not active
TZ = dt.timezone(dt.timedelta(hours=7))


def now():
    return dt.datetime.now(TZ).isoformat(timespec="seconds")


def append(**event):
    HOME.mkdir(parents=True, mode=0o700, exist_ok=True)
    line = json.dumps(dict(at=now(), **event), sort_keys=True) + "\n"
    with (HOME / "events.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with EVENTS.open("a") as stream:
            stream.write(line)
            stream.flush()
            os.fsync(stream.fileno())


def events():
    if not EVENTS.exists():
        return []
    out = []
    for line in EVENTS.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def _project(cwd):
    for p in [Path(cwd), *Path(cwd).parents]:
        if (p / ".git").exists():
            return p.name
    return None


def accelerator(meta, acc):
    shape = str(acc or meta.get("machine_shape") or "").lower()
    if shape in ("none", "cpu"):
        shape = ""
    if "tpu" in shape or str(meta.get("enable_tpu")).lower() == "true":
        return "tpu"
    if shape or str(meta.get("enable_gpu")).lower() == "true":
        return "gpu"
    return "cpu"


def _ref(text):
    """owner/slug from 'owner/slug', '/code/owner/slug' or 'https://www.kaggle.com/code/owner/slug[/...]'."""
    parts = [p for p in str(text).split("?")[0].split("/") if p]
    if "code" in parts:
        parts = parts[parts.index("code") + 1:]
    return "/".join(parts[:2]).lower()


def record_push(folder, acc, reply=None, error=None, account=None):
    """Called by push_guard after every push attempt. Never raises: the push itself must not fail on bookkeeping."""
    try:
        meta = json.loads((Path(folder) / "kernel-metadata.json").read_text())
    except (OSError, ValueError, TypeError):
        meta = {}
    try:
        ref = _ref(meta.get("id") or getattr(reply, "ref", None) or "")
        version = getattr(reply, "version_number", None) if reply is not None else None
        reply_error = getattr(reply, "error", None) if reply is not None else None
        accepted = bool(version) and not reply_error and error is None
        append(kind="push", ref=ref, version=version, exact=f"{ref}/{version}" if accepted else None,
               accepted=accepted, error=str(reply_error or error or "")[:300] or None,
               account=(account or ref.split("/")[0] or "").lower(), accelerator=accelerator(meta, acc),
               title=meta.get("title"), folder=str(Path(folder).resolve()) if folder else None,
               datasets=meta.get("dataset_sources"), kernels=meta.get("kernel_sources"),
               cwd=os.getcwd(), project=_project(os.getcwd()), script=" ".join(sys.argv[:3])[:300],
               tag=os.environ.get("KAGGLE_KERNEL_TAG"))
    except Exception as exc:  # noqa: BLE001
        print(f"kernel registry: push not recorded ({type(exc).__name__})", file=sys.stderr)


def state():
    """Fold events into one row per exact ref (owner/slug/version)."""
    rows = {}
    for e in events():
        exact = e.get("exact")
        if not exact:
            continue
        row = rows.setdefault(exact, dict(exact=exact, owner=exact.split("/")[0]))
        if e["kind"] in ("push", "backfill"):
            for k in ("accelerator", "project", "script", "tag", "title", "folder", "datasets"):
                if e.get(k) is not None:
                    row[k] = e[k]
            row.setdefault("pushed", e["at"])
            if e.get("status"):
                row.update(status=e["status"], checked=e["at"])
            row.setdefault("status", "PUSHED")
        elif e["kind"] == "status":
            row.update(status=e["status"], checked=e["at"])
        elif e["kind"] == "note":
            for k in ("collector", "purpose"):
                if e.get(k):
                    row[k] = e[k]
    for exact in [k for k, r in rows.items() if "pushed" not in r]:
        rows.pop(exact)               # a note/status for a ref the registry never saw pushed: `backfill` adopts it
    for row in rows.values():
        age = (dt.datetime.now(TZ) - dt.datetime.fromisoformat(row["pushed"])).total_seconds() / 3600
        row["age_h"] = round(age, 1)
        row["open"] = row["status"] not in TERMINAL
        if row["open"] and age > OPEN_HOURS:
            row["status"] = "STALE"
    return rows


def _latest_versions(rows):
    """Only the newest version of a slug can be running: older versions of the same slug are superseded."""
    best = {}
    for exact, row in rows.items():
        ref, v = exact.rsplit("/", 1)
        if ref not in best or int(v) > int(best[ref].rsplit("/", 1)[1]):
            best[ref] = exact
    return {best[r]: rows[best[r]] for r in best}


def query(owner, exacts):
    """Status for exact refs of one owner, run under that owner's saved credentials. Returns {exact: STATUS}."""
    script = Path(__file__).resolve()
    try:
        p = subprocess.run([sys.executable, str(KAGGLE_AS), owner, "--", sys.executable, str(script), "_query", *exacts],
                           capture_output=True, text=True, timeout=60 + 3 * len(exacts))
    except subprocess.TimeoutExpired:
        return {e: "QUERY_ERROR" for e in exacts}
    try:
        return json.loads(p.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError):
        return {e: "QUERY_ERROR" for e in exacts}


def _query(exacts):
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    out, bad = {}, 0
    for exact in exacts:
        if bad >= 3:
            out[exact] = "QUERY_ERROR"
            continue
        ref = exact.rsplit("/", 1)[0]
        try:
            out[exact] = api.kernels_status(ref).status.name
            bad = 0
        except Exception as exc:  # noqa: BLE001
            code = getattr(getattr(exc, "response", None), "status_code", None)
            out[exact] = "QUERY_ERROR"
            bad += code in (404, 429)
        time.sleep(1)
    print(json.dumps(out))


def refresh(rows, max_age):
    """Ask only for open refs (newest version of each slug) whose status is older than max_age seconds."""
    due = {}
    for exact, row in _latest_versions(rows).items():
        checked = row.get("checked")
        fresh = checked and (dt.datetime.now(TZ) - dt.datetime.fromisoformat(checked)).total_seconds() < max_age
        if row["open"] and row["status"] != "STALE" and not fresh:
            due.setdefault(row["owner"], []).append(exact)
    for owner, exacts in sorted(due.items()):
        for exact, status in query(owner, exacts).items():
            # Kaggle status answers for the slug's newest version: record it only when this is that version.
            append(kind="status", exact=exact, status=status)
    return state()


def active(rows, owners=None, kind="all"):
    out = []
    for exact, row in _latest_versions(rows).items():
        if owners and row["owner"] not in owners:
            continue
        if kind != "all" and row.get("accelerator") != kind and not (kind == "gpu" and row.get("accelerator") == "tpu"):
            continue
        if row["open"]:
            out.append(row)
    return sorted(out, key=lambda r: (r["owner"], r["pushed"]))


def cmd_backfill(args):
    """Adopt kernels pushed before the registry existed: listing (24 h) + exact refs found in ledgers/logs."""
    owners = [o.lower() for o in args.owner]
    pat = re.compile(r"\b(" + "|".join(map(re.escape, owners)) + r")/([a-z0-9][a-z0-9-]{2,80})(?:/(\d{1,3}))?\b")
    found = {}
    cutoff = time.time() - args.days * 86400
    for top in args.scan:
        for dp, dn, fn in os.walk(top):
            dn[:] = [d for d in dn if d not in ("pulls", "staging", "__pycache__", ".git")]
            for f in fn:
                if not f.endswith((".json", ".jsonl", ".log", ".csv", ".txt")):
                    continue
                p = os.path.join(dp, f)
                try:
                    if os.path.getmtime(p) < cutoff or os.path.getsize(p) > 50e6:
                        continue
                    text = open(p, errors="ignore").read()
                except OSError:
                    continue
                for o, s, v in pat.findall(text):
                    found.setdefault(f"{o}/{s}", set()).add(int(v) if v else 0)
    script = Path(__file__).resolve()
    known = {e.rsplit("/", 1)[0] for e in state()}
    for owner in owners:
        p = subprocess.run([sys.executable, str(KAGGLE_AS), owner, "--", sys.executable, str(script), "_backfill",
                            *sorted(r for r in found if r.startswith(owner + "/") and r not in known)],
                           capture_output=True, text=True, timeout=1800)
        try:
            rows = json.loads(p.stdout.strip().splitlines()[-1])
        except (IndexError, ValueError):
            print(owner, "QUERY_ERROR")
            continue
        for ref, version, status, acc, title in rows:
            if status in ACTIVE or args.all:
                append(kind="backfill", exact=f"{ref}/{version}", status=status, accelerator=acc, title=title)
            print(owner, f"{ref}/{version}", status, acc)
        append(kind="backfilled", account=owner, scanned=len(rows))


def _backfill(refs):
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest
    api = KaggleApi()
    api.authenticate()
    me = None
    listed = set()
    for k in api.kernels_list(mine=True, page_size=100, sort_by="dateRun") or []:
        if k.ref and (k.last_run_time is None or
                      time.time() - k.last_run_time.replace(tzinfo=dt.timezone.utc).timestamp() < 86400):
            listed.add(k.ref.lower())
            me = me or k.ref.split("/")[0].lower()
    out, bad = [], 0
    for ref in sorted(set(refs) | listed):
        if bad >= 3:
            print(json.dumps(out)), sys.exit(0)
        try:
            status = api.kernels_status(ref).status.name
            bad = 0
            if status not in ACTIVE and "--all" not in sys.argv:
                time.sleep(1)
                continue
            owner, slug = ref.split("/")
            req = ApiGetKernelRequest()
            req.user_name, req.kernel_slug = owner, slug
            with api.build_kaggle_client() as k:
                m = k.kernels.kernels_api_client.get_kernel(req).metadata
            acc = accelerator({"enable_gpu": m.enable_gpu, "enable_tpu": m.enable_tpu,
                               "machine_shape": m.machine_shape}, None)
            out.append([ref, m.current_version_number, status, acc, m.title])
        except Exception as exc:  # noqa: BLE001
            code = getattr(getattr(exc, "response", None), "status_code", None)
            bad += code == 429 or (code == 404 and ref in listed)
        time.sleep(1)
    print(json.dumps(out))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "_query":
        return _query(sys.argv[2:])
    if len(sys.argv) > 1 and sys.argv[1] == "_backfill":
        return _backfill(sys.argv[2:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("active", "slots"):
        s = sub.add_parser(name)
        s.add_argument("--owner", nargs="*")
        s.add_argument("--refresh", action="store_true")
        s.add_argument("--max-age", type=int, default=900)
        s.add_argument("--json", action="store_true")
        if name == "active":
            s.add_argument("--kind", choices=("gpu", "cpu", "all"), default="all")
        else:
            s.add_argument("--quota", help="kaggle_quota.py --out file to add gpu_left")
    s = sub.add_parser("show")
    s.add_argument("ref")
    s = sub.add_parser("note")
    s.add_argument("exact")
    s.add_argument("--collector", required=True)
    s.add_argument("--purpose")
    s = sub.add_parser("status")
    s.add_argument("exact", nargs="+")
    s = sub.add_parser("backfill")
    s.add_argument("--owner", nargs="+", required=True)
    s.add_argument("--scan", nargs="*", default=[])
    s.add_argument("--days", type=float, default=2)
    s.add_argument("--all", action="store_true", help="also record terminal kernels")
    a = ap.parse_args()

    if a.cmd == "backfill":
        return cmd_backfill(a)
    if a.cmd == "note":
        assert re.fullmatch(r"[\w-]+/[\w-]+/\d+", a.exact), "exact owner/slug/version required"
        return append(kind="note", exact=a.exact.lower(), collector=a.collector, purpose=a.purpose)
    if a.cmd == "status":
        by = {}
        for e in a.exact:
            assert re.fullmatch(r"[\w-]+/[\w-]+/\d+", e), "exact owner/slug/version required"
            by.setdefault(e.split("/")[0].lower(), []).append(e.lower())
        for owner, ex in by.items():
            for exact, st in query(owner, ex).items():
                append(kind="status", exact=exact, status=st)
                print(exact, st)
        return
    rows = state()
    owners = {o.lower() for o in a.owner} if getattr(a, "owner", None) else None
    if getattr(a, "refresh", False):
        rows = refresh({k: v for k, v in rows.items() if not owners or v["owner"] in owners}, a.max_age) | {
            k: v for k, v in rows.items() if owners and v["owner"] not in owners}
    if a.cmd == "show":
        key = a.ref.lower()
        for e in events():
            if e.get("exact") and (e["exact"] == key or e["exact"].startswith(key + "/")
                                   or e["exact"].split("/")[1] == key) or e.get("ref") == key:
                print(json.dumps(e, ensure_ascii=False))
        return
    if a.cmd == "active":
        out = active(rows, owners, a.kind)
        if a.json:
            return print(json.dumps(out, indent=1, ensure_ascii=False))
        for r in out:
            print(f"{r['exact']:55} {r.get('accelerator','?'):4} {r['status']:12} {r['age_h']:5}h "
                  f"{r.get('project') or '-':22} {r.get('collector') or r.get('tag') or ''}")
        return
    if a.cmd == "slots":
        quota = json.loads(Path(a.quota).read_text())["accounts"] if a.quota else {}
        evs = events()
        last = {}
        for e in evs:                       # an MCP write after the owner's last backfill leaves an unrecorded kernel
            if e["kind"] in ("backfilled", "mcp_write"):
                last[e["account"]] = e["kind"]
        adopted = {o for o, k in last.items() if k == "backfilled"}
        act = active(rows, owners)
        names = sorted(owners or {r["owner"] for r in act} | set(quota))
        table = []
        for o in names:
            mine = [r for r in act if r["owner"] == o]
            gpu = [r for r in mine if r.get("accelerator") in ("gpu", "tpu")]
            unknown = [r for r in mine if r["status"] in ("QUERY_ERROR", "PUSHED")]
            table.append(dict(owner=o, gpu_active=len(gpu), cpu_active=len(mine) - len(gpu),
                              gpu_free=max(GPU_SLOTS - len(gpu), 0), unknown=len(unknown),
                              gpu_left=quota.get(o, {}).get("gpu_left"), refs=[r["exact"] for r in gpu]))
        if a.json:
            return print(json.dumps(table, indent=1))
        for t in table:
            gl = "-" if t["gpu_left"] is None else f"{t['gpu_left']:.1f}h"
            flag = ("  UNVERIFIED" if t["unknown"] else "") + ("" if t["owner"] in adopted else "  NO_BACKFILL")
            print(f"{t['owner']:22} gpu {t['gpu_active']}/{GPU_SLOTS} cpu {t['cpu_active']:2} quota {gl:7}"
                  f"{flag}  {' '.join(t['refs'])}")


if __name__ == "__main__":
    main()
