#!/usr/bin/env python3
"""The Model page of the Agent TH desktop app: which of the agent's tested models are downloaded, and downloading the others.

    python tools/models.py list [--check]       one JSON line: models (grouped by target repo) with their slots;
                                                --check also asks Hugging Face for unknown sizes (page open / Refresh)
    python tools/models.py download <repo_id>   starts a background download (target + every draft its slots use)
    python tools/models.py cancel <repo_id>
    python tools/models.py delete_info <repo_id>   what a delete would remove and free, or why it is refused (changes nothing)
    python tools/models.py delete <repo_id>        deletes the model, or what an unfinished download left; the page asks first

Only the slots in the agent's model_slots.json are offered (the tested ones). "Downloaded" is decided by the agent's own
model_slots.preflight_slot (pinned revision present, weights complete, refs/main not moved), so the page and the agent can
never disagree. Downloads use the pinned commit (`snapshot_download(revision=<commit>)`), which never moves refs/main, run
one at a time, outlive the app, and resume where they stopped.
Run with the agent's `mlx` env python (huggingface_hub). State: ~/.agent_th_ui/downloads/.
"""
from __future__ import annotations

import fcntl
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

AGENT_DIR = Path(os.environ.get("AGENT_TH_DIR") or Path(__file__).resolve().parent.parent.parent)   # tools/ -> UI folder -> repo root
sys.path.insert(0, str(AGENT_DIR))
import model_slots  # noqa: E402  (the agent's registry and preflight)

STATE = Path(os.environ.get("AGENT_TH_UI_STATE") or Path.home() / ".agent_th_ui") / "downloads"
RUNTIME_SETTINGS = Path(os.environ.get("V2_RUNTIME_SETTINGS_PATH") or AGENT_DIR / "workspace" / "runtime_settings.json")
GB = 1e9
STALL_S = float(os.environ.get("AGENT_TH_DL_STALL_S") or 180)      # no new byte for this long = restart the download
RETRY_WAIT_S = float(os.environ.get("AGENT_TH_DL_RETRY_S") or 10)
MAX_IDLE_TRIES = 5
SPEED_WINDOW_S = 60    # files grow in bursts (the downloader buffers in RAM), so speed is averaged over this long
ETA_AFTER_S = 40       # and no remaining time is shown before this much was measured
# Peak phys_footprint (GiB) of the model server for a native-AR slot, measured on an M5 48 GB: each slot loaded fresh, one
# 4.6k-token prompt + 300 tokens out. Long chats need more. A model not measured yet shows "not measured", never a guess
# (a figure measured with a speed-up (DFlash) would not apply to Agent TH's native AR).
RAM_GB = {
    # Only models measured on this project's own launcher are listed; the others show no RAM figure.
    "mlx-community/Qwen3.8-27B-4bit": 31.8,               # dense 27B: prefill peaks above a 35B MoE
}
RAM_NOTE = "วัดที่ prompt 4.6k token · บทสนทนายาวใช้มากกว่านี้"
RAM_NOTES: dict[str, str] = {}
VISION: set[str] = set()  # labels of text-only families (every current model reads images)


def safe(repo: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", repo)


def cache_root() -> Path:
    return model_slots._default_hf_cache_root()


def repo_bytes(repo: str, revision: str) -> int:
    """Bytes on disk of one pinned snapshot (blobs it points at, plus .incomplete parts while downloading)."""
    repo_dir = model_slots._repo_cache_dir(cache_root(), repo)
    snap = repo_dir / "snapshots" / revision
    total = 0
    seen = set()
    if snap.is_dir():
        for f in snap.rglob("*"):
            try:
                real = f.resolve()
                if real.is_file() and real not in seen:
                    seen.add(real)
                    total += real.stat().st_size
            except OSError:
                pass
    blobs = repo_dir / "blobs"
    if blobs.is_dir():
        total += sum(p.stat().st_size for p in blobs.glob("*.incomplete") if p.is_file())
    return total


_NETWORK = {"allowed": False, "down": False}   # set by `list --check` (the page opening, or the user's Refresh)


def expected_bytes(repo: str, revision: str) -> int | None:
    """Total size of the pinned snapshot. A known size is remembered for good; an unknown one is asked from Hugging Face
    only by `list --check` (ask when the page opens or Refresh is pressed, never on a timer), with one
    plain 5 s request; after a failure the other repos are not asked in that same run. huggingface_hub's own client was
    retrying for over 5 minutes per call when offline."""
    STATE.mkdir(parents=True, exist_ok=True)
    cache = STATE / "sizes.json"
    try:
        sizes = json.loads(cache.read_text())
    except (OSError, ValueError):
        sizes = {}
    key = f"{repo}@{revision}"
    if key in sizes:
        return sizes[key]
    if not _NETWORK["allowed"] or _NETWORK["down"]:
        return None
    import urllib.request
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    try:
        with urllib.request.urlopen(f"{endpoint}/api/models/{repo}/revision/{revision}?blobs=true", timeout=5) as r:
            info = json.loads(r.read())
        total = sum(int(s.get("size") or 0) for s in info.get("siblings") or [])
    except Exception:  # offline, rate limited, gated: the page shows the size after a later Refresh
        _NETWORK["down"] = True
        return None
    sizes[key] = total
    cache.write_text(json.dumps(sizes))
    return total


def pid_alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, TypeError, ValueError):
        return False


def read_state(repo: str) -> dict:
    try:
        d = json.loads((STATE / f"{safe(repo)}.json").read_text())
    except (OSError, ValueError):
        return {"state": "none"}
    if d.get("state") in ("queued", "downloading") and not pid_alive(d.get("pid")) and time.time() - d.get("started", 0) > 15:
        d["state"] = "stopped"
    return d


def write_state(repo: str, **fields) -> None:
    STATE.mkdir(parents=True, exist_ok=True)
    path = STATE / f"{safe(repo)}.json"
    try:
        d = json.loads(path.read_text())
    except (OSError, ValueError):
        d = {}
    d.update(fields)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(d))
    tmp.replace(path)


def speed_path(repo: str) -> Path:
    return STATE / f"{safe(repo)}.speed.json"  # apart from the state file: the worker writes it while cancel() writes that


def record_speed(repo: str, samples: list, done: int) -> None:
    """Append (now, bytes on disk) and publish the average speed over the last SPEED_WINDOW_S."""
    now = time.time()
    samples.append((now, done))
    while len(samples) > 2 and now - samples[1][0] >= SPEED_WINDOW_S:
        samples.pop(0)
    span = now - samples[0][0]
    if span < 1:
        return
    tmp = speed_path(repo).with_suffix(".tmp")
    tmp.write_text(json.dumps({"at": now, "span": span, "bps": max(0.0, (done - samples[0][1]) / span)}))
    tmp.replace(speed_path(repo))


def progress(repo: str, done: int, total: int | None) -> dict:
    """Speed (MB/s) and remaining seconds of a running download; None = still measuring."""
    try:
        s = json.loads(speed_path(repo).read_text())
    except (OSError, ValueError):
        return {"speed_mbps": None, "eta_s": None}
    if time.time() - s["at"] > 30:
        return {"speed_mbps": None, "eta_s": None}
    eta = (total - done) / s["bps"] if total and s["bps"] > 1e5 and s["span"] >= ETA_AFTER_S else None
    return {"speed_mbps": round(s["bps"] / 1e6, 1), "eta_s": round(max(0, eta)) if eta is not None else None}


def family(label: str) -> str:
    return label.split(" · ")[0].strip()


def set_main_ref(repo: str, revision: str) -> str | None:
    """Point an existing refs/main at `revision`; returns the old value when it changed."""
    ref = model_slots._repo_cache_dir(cache_root(), repo) / "refs" / "main"
    if not ref.is_file():
        return None
    old = ref.read_text().strip()
    if old == revision:
        return None
    tmp = ref.with_name(f".main.{os.getpid()}")
    tmp.write_text(revision)
    os.replace(tmp, ref)
    return old


def check(slot) -> tuple[bool, str]:
    """(ready, reason) from the agent's preflight. Any tool that asks the Hub for the newest version moves refs/main, and
    the agent then refuses a model that is complete on disk (the page offered to download it again). So on a failure put the ref back on the pinned commit; keep that only if the preflight then passes."""
    try:
        model_slots.preflight_slot(slot)
        return True, ""
    except Exception as e:  # ModelSlotError and anything unreadable: not usable yet
        reason = str(e)[:200]
    moved = []
    try:
        for a in filter(None, (slot.target, slot.draft)):
            old = set_main_ref(a.repo_id, a.revision)
            if old:
                moved.append((a.repo_id, old))
        if moved:
            model_slots.preflight_slot(slot)
            return True, ""
    except Exception:
        for repo, old in moved:
            set_main_ref(repo, old)
    return False, reason


def models() -> list[dict]:
    reg = model_slots.current_registry()
    groups: dict[str, dict] = {}
    for slot in reg.slots:
        g = groups.setdefault(slot.target.repo_id, {
            "id": slot.target.repo_id, "name": family(slot.label), "revision": slot.target.revision,
            "vision": family(slot.label) not in VISION, "ram_gb": RAM_GB.get(slot.target.repo_id),
            "ram_note": RAM_NOTES.get(slot.target.repo_id, RAM_NOTE) if slot.target.repo_id in RAM_GB else "",
            "repos": {slot.target.repo_id: slot.target.revision}, "variants": [],
        })
        if slot.draft and slot.selectable:  # a switched-off speed-up is not worth its download
            g["repos"][slot.draft.repo_id] = slot.draft.revision
        ready, reason = check(slot)
        g["variants"].append({"slot_id": slot.slot_id, "label": slot.label, "acceleration": slot.acceleration_mode,
                              "selectable": slot.selectable, "ready": ready, "reason": reason})
    out = []
    for g in groups.values():
        needed = [v for v in g["variants"] if v["selectable"]] or g["variants"]
        all_ready = all(v["ready"] for v in needed)
        done = sum(repo_bytes(r, rev) for r, rev in g["repos"].items())
        sizes = [expected_bytes(r, rev) if not all_ready else None for r, rev in g["repos"].items()]
        total = done if all_ready else (sum(sizes) if all(s is not None for s in sizes) else None)
        dl = read_state(g["id"])
        target_ready = any(v["ready"] for v in needed)
        state = "installed" if all_ready else dl["state"] if dl["state"] in ("queued", "downloading") else ("partial" if target_ready else "missing")
        g.update(state=state, size_gb=round((total or done) / GB, 1) if (total or done) else None, done_gb=round(done / GB, 1),
                 percent=round(100 * done / total, 1) if total else (100.0 if all_ready else None),
                 download={k: dl.get(k) for k in ("state", "error", "started", "finished")})
        if state == "downloading":
            g["download"].update(progress(g["id"], done, total))
        g["leftover_gb"] = None  # files of a model that is not usable: an unfinished download that can be deleted
        if state not in ("installed", "queued", "downloading"):
            left = sum(real_files(owned_repos(g["id"])).values())
            g["leftover_gb"] = max(0.1, round(left / GB, 1)) if left else None
        g["repos"] = [{"repo_id": r, "revision": rev} for r, rev in g["repos"].items()]
        out.append(g)
    return out


def machine() -> dict:
    ram = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout.strip() or 0)
    st = os.statvfs(str(Path.home()))
    return {"ram_gb": round(ram / 2**30), "disk_free_gb": round(st.f_bavail * st.f_frsize / GB, 1),
            "chip": subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()}


def start_download(repo: str) -> dict:
    group = next((m for m in models() if m["id"] == repo), None)
    if group is None:
        return {"ok": False, "error": f"not one of the tested models: {repo}"}
    if group["state"] == "installed":
        return {"ok": True, "state": "installed"}
    if group["state"] in ("queued", "downloading"):
        return {"ok": True, "state": group["state"], "note": "already downloading"}
    STATE.mkdir(parents=True, exist_ok=True)
    log = STATE / f"{safe(repo)}.log"
    write_state(repo, state="queued", pid=None, started=time.time(), finished=None, error=None)
    with open(log, "ab") as out:
        proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "_worker", repo], stdin=subprocess.DEVNULL,
                                stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
    write_state(repo, pid=proc.pid)
    return {"ok": True, "state": "queued"}


def cancel(repo: str) -> dict:
    dl = read_state(repo)
    if dl["state"] not in ("queued", "downloading"):
        return {"ok": True, "state": dl["state"], "note": "nothing to cancel"}
    try:
        os.killpg(int(dl["pid"]), signal.SIGTERM)
    except (OSError, TypeError, ValueError):
        pass
    write_state(repo, state="cancelled", finished=time.time())
    return {"ok": True, "state": "cancelled", "note": "files so far are kept: download again to resume"}


def owned_repos(repo: str) -> list[Path]:
    """Cache folders that belong to this model alone: its target and every draft no other model uses."""
    mine, others = set(), set()
    for slot in model_slots.current_registry().slots:
        ids = {slot.target.repo_id} | ({slot.draft.repo_id} if slot.draft else set())
        (mine if slot.target.repo_id == repo else others).update(ids)
    root = cache_root()
    dirs = [model_slots._repo_cache_dir(root, r) for r in sorted(mine - others)]
    return [d for d in dirs if d.is_dir() and not d.is_symlink() and d.parent == root and d.name.startswith("models--")]


def walk_files(top: Path):
    for folder, _dirs, names in os.walk(top):
        for name in names:
            yield Path(folder) / name


def real_files(dirs: list[Path]) -> dict[tuple, int]:
    """(device, inode) -> bytes of every file in or symlinked from these folders."""
    out = {}
    for d in dirs:
        for f in walk_files(d):
            try:
                s = f.stat()
            except OSError:  # a dangling link
                continue
            out[(s.st_dev, s.st_ino)] = s.st_blocks * 512
    return out


def delete_plan(repo: str) -> dict:
    """Everything a delete removes. One file can have several names (hard links): the model's cache folder, the shared
    `hub/blobs` store and a ~/Models folder of the user's. Space comes back only when all are gone, so all are listed; a
    shared blob that another model also uses stays."""
    root, home = cache_root(), Path.home()
    dirs = owned_repos(repo)
    files = real_files(dirs)
    others = [d for d in root.glob("models--*") if d.is_dir() and d not in dirs]
    in_others = set(real_files(others))
    twins, places = [], []
    if (root / "blobs").is_dir():
        for f in walk_files(root / "blobs"):
            s = f.lstat()
            if (s.st_dev, s.st_ino) in files and (s.st_dev, s.st_ino) not in in_others:
                twins.append(f)
    models_dir = home / "Models"
    for folder in sorted(models_dir.iterdir()) if files and models_dir.is_dir() else []:
        if folder.is_symlink() or not folder.is_dir():
            continue
        same = [f for f in walk_files(folder) if not f.is_symlink() and (f.stat().st_dev, f.stat().st_ino) in files]
        if any(f.suffix in (".safetensors", ".gguf") for f in same):
            twins += same
            places.append(folder)
    # rebuilt by the agent when the model is loaded again
    slots = [s for s in model_slots.current_registry().slots if s.target.repo_id == repo]
    derived = {home / ".cache" / "endeavor_vision_spill" / f"{repo.replace('/', '_')}_{s.target.revision}" for s in slots}
    derived = sorted(d for d in derived if d.is_dir() and not d.is_symlink())

    names: dict[tuple, int] = {}
    for f in [f for d in dirs for f in walk_files(d)] + twins:
        s = f.lstat()
        names[(s.st_dev, s.st_ino)] = names.get((s.st_dev, s.st_ino), 0) + 1
    links = {}
    for f in [f for d in dirs for f in walk_files(d)] + twins:
        if not f.is_symlink():
            s = f.stat()
            links[(s.st_dev, s.st_ino)] = s.st_nlink
    freed = sum(files[k] for k, n in links.items() if n == names[k] and k in files) + sum(real_files(derived).values())
    kept = sum(files[k] for k, n in links.items() if n != names[k] and k in files)
    return {"dirs": dirs, "twins": twins, "places": places, "derived": derived, "freed": freed, "kept": kept}


def in_use(repo: str, plan: dict) -> str | None:
    """Why this model must not be deleted now."""
    if read_state(repo)["state"] in ("queued", "downloading"):
        return "กำลังดาวน์โหลดอยู่ กดหยุดก่อน"
    try:
        chosen = json.loads(RUNTIME_SETTINGS.read_text())
    except (OSError, ValueError):
        chosen = {}
    registry = model_slots.current_registry()  # without readable settings the agent runs the registry default
    if (chosen.get("model") or registry.get(registry.default_slot_id).target.repo_id) == repo:
        return "เป็นโมเดลที่เลือกใช้อยู่ สลับไปใช้ตัวอื่นที่หน้าตั้งค่าก่อน"
    big = [str(f) for d in plan["dirs"] for f in walk_files(d) if not f.is_symlink() and f.stat().st_size > 50e6]
    big += [str(f) for f in plan["twins"] if f.stat().st_size > 50e6]
    if big:
        try:
            r = subprocess.run(["/usr/sbin/lsof", "-w", "-t", "--", *big], capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            return "ตรวจไม่ได้ว่ามีโปรแกรมใช้ไฟล์อยู่หรือไม่ ลองใหม่อีกครั้ง"
        if r.stdout.strip():
            return "มีโปรแกรมกำลังเปิดไฟล์ของโมเดลนี้อยู่ ปิดก่อนแล้วลองใหม่"
    return None


def delete(repo: str, really: bool) -> dict:
    if not any(s.target.repo_id == repo for s in model_slots.current_registry().slots):
        return {"ok": False, "error": f"not one of the tested models: {repo}"}
    plan = delete_plan(repo)
    if not plan["dirs"]:
        return {"ok": False, "error": "ไม่มีไฟล์ของโมเดลนี้ในเครื่อง"}
    reason = in_use(repo, plan)
    if reason:
        return {"ok": False, "error": reason}
    info = {"ok": True, "freed_gb": round(plan["freed"] / GB, 1), "kept_gb": round(plan["kept"] / GB, 1),
            "folders": [str(p).replace(str(Path.home()), "~", 1) for p in plan["dirs"] + plan["places"]]}
    if not really:
        return info
    try:
        for f in plan["twins"]:
            f.unlink(missing_ok=True)
        for folder in plan["places"]:  # the user's own notes in that folder stay; only download metadata goes with it
            if not any(f for f in walk_files(folder) if folder / ".cache" not in f.parents and f.name != ".DS_Store"):
                shutil.rmtree(folder)
        for d in plan["dirs"] + plan["derived"]:
            shutil.rmtree(d)
        for d in plan["dirs"]:
            shutil.rmtree(cache_root() / ".locks" / d.name, ignore_errors=True)
    except OSError as e:
        return {"ok": False, "error": f"ลบได้ไม่ครบ กดลบอีกครั้ง: {e}"[:300]}
    for suffix in (".json", ".log", ".err", ".speed.json", ".http"):
        (STATE / f"{safe(repo)}{suffix}").unlink(missing_ok=True)
    return info


def http_path(repo: str) -> Path:
    return STATE / f"{safe(repo)}.http"  # present = this download goes over plain HTTP until it is complete


def use_http(repo: str) -> None:
    """Leave the Xet downloader for this repo. Xet holds data in RAM and starts a file again after a restart, so on a slow
    line it writes nothing for minutes and every restart loses what had arrived. Plain HTTP writes as it receives and
    resumes. Xet's unfinished parts are removed first: HTTP would append to them."""
    if http_path(repo).exists():
        return
    for part in (model_slots._repo_cache_dir(cache_root(), repo) / "blobs").glob("*.incomplete"):
        part.unlink(missing_ok=True)
    http_path(repo).touch()


def fetch(repo: str, revision: str) -> int:
    from huggingface_hub import snapshot_download
    if os.environ.get("HF_HUB_DISABLE_XET"):
        from huggingface_hub import constants
        constants.DOWNLOAD_CHUNK_SIZE = 1024 * 1024  # 10 MB by default: too rare a write for a slow line and 8 files at once
    snapshot_download(repo, revision=revision)  # a commit pin: refs/main is never moved
    set_main_ref(repo, revision)  # the pinned files are complete now; see check() for why it may point elsewhere
    return 0


def supervised_fetch(repo: str, revision: str, tick=lambda: None) -> str | None:
    """Run one snapshot download in a child and restart it when no byte arrives for STALL_S: a connection can hang for
    good without an error. Finished files are kept between tries.
    None = complete, else the last error after MAX_IDLE_TRIES tries in a row that brought nothing."""
    idle, error = 0, "no data"
    while idle < MAX_IDLE_TRIES:
        first = last = repo_bytes(repo, revision)
        moved = time.time()
        err = STATE / f"{safe(repo)}.err"
        env = {**os.environ, **({"HF_HUB_DISABLE_XET": "1"} if http_path(repo).exists() else {})}
        with open(err, "wb") as out:  # same process group as this worker, so cancel() stops both
            child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "_fetch", repo, revision],
                                     stdin=subprocess.DEVNULL, stderr=out, env=env)
        stalled = False
        while child.poll() is None:
            time.sleep(min(5, STALL_S / 4))
            size = repo_bytes(repo, revision)
            tick()
            if size != last:
                last, moved = size, time.time()
            elif time.time() - moved > STALL_S:
                stalled = True
                child.kill()
                child.wait()
        if child.returncode == 0:
            err.unlink(missing_ok=True)
            http_path(repo).unlink(missing_ok=True)
            return None
        lines = err.read_text(errors="replace").strip().splitlines()
        error = f"no data for {STALL_S:.0f} s" if stalled else (lines[-1] if lines else f"exit {child.returncode}")
        idle = 0 if last > first else idle + 1
        if stalled:
            use_http(repo)
        print(time.strftime("[%F %T] ") + f"restart ({idle}/{MAX_IDLE_TRIES} without progress): {error[:200]}", flush=True)
        if idle < MAX_IDLE_TRIES:
            time.sleep(RETRY_WAIT_S * max(1, idle))
    return error


def worker(repo: str) -> int:
    write_state(repo, state="queued", pid=os.getpid())
    os.environ.pop("HF_HUB_OFFLINE", None)
    os.environ.pop("TRANSFORMERS_OFFLINE", None)
    with open(STATE / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # one at a time: the network is the limit
        write_state(repo, state="downloading", pid=os.getpid())
        group = next(m for m in models() if m["id"] == repo)
        samples: list = []
        speed_path(repo).unlink(missing_ok=True)

        def tick():
            record_speed(repo, samples, sum(repo_bytes(r["repo_id"], r["revision"]) for r in group["repos"]))
        try:
            tick()
            for r in group["repos"]:
                print(time.strftime("[%F %T] ") + f"download {r['repo_id']}@{r['revision']}", flush=True)
                error = supervised_fetch(r["repo_id"], r["revision"], tick)
                if error:
                    raise RuntimeError(error)
        except Exception as e:
            write_state(repo, state="error", finished=time.time(), error=str(e)[:300])
            return 1
        after = next(m for m in models() if m["id"] == repo)
        if after["state"] == "installed":
            write_state(repo, state="done", finished=time.time(), error=None)
        else:
            bad = [v["reason"] for v in after["variants"] if v["selectable"] and not v["ready"]]
            write_state(repo, state="error", finished=time.time(), error=(bad[0] if bad else "not complete"))
    return 0


def main() -> int:
    args = sys.argv[1:] or ["list"]
    if args[0] == "_worker":
        return worker(args[1])
    if args[0] == "_fetch":
        return fetch(args[1], args[2])
    if args[0] == "list":
        _NETWORK["allowed"] = "--check" in args[1:]
        out = {"ok": True, "machine": machine(), "models": models()}
    elif args[0] in ("download", "cancel") and len(args) == 2:
        out = start_download(args[1]) if args[0] == "download" else cancel(args[1])
    elif args[0] in ("delete_info", "delete") and len(args) == 2:
        out = delete(args[1], really=args[0] == "delete")
    else:
        out = {"ok": False, "error": "usage: models.py list | download <repo_id> | cancel | delete_info | delete <repo_id>"}
    print(json.dumps(out, ensure_ascii=False))
    return 0 if out.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
