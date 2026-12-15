"""Independent session supervisor and final_test.sh environmental policy."""

import ctypes
import os
import re
import signal
import subprocess
import sys
import time

from tools.certify.identity import GIB, LIMIT


class Safety(Exception):
    pass


def output(*args):
    try:
        return subprocess.run(args, text=True, capture_output=True, timeout=20, check=False).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def number(pattern, text):
    hits = re.findall(pattern, text)
    return float(hits[-1]) if hits else None


def snapshot(idle=False):
    therm = output("pmset", "-g", "therm")
    power = re.search("drawing from '([^']+)'", output("pmset", "-g", "batt"))
    s = {
        "limit": number(r"CPU_Speed_Limit\s*=\s*(\d+)", therm),
        "sched": number(r"CPU_Scheduler_Limit\s*=\s*(\d+)", therm),
        "cpus": number(r"CPU_Available_CPUs\s*=\s*(\d+)", therm),
        "lowpower": number(r"lowpowermode\s+(\d)", output("pmset", "-g")),
        "power": power[1] if power else None,
        "free": number(r"free percentage: (\d+)%", output("memory_pressure", "-Q")),
        "swap": number(r"used = ([\d.]+)M", output("sysctl", "-n", "vm.swapusage")),
        "pressure": number(r"(\d+)", output("sysctl", "-n", "kern.memorystatus_vm_pressure_level")),
    }
    # Recent macOS prints only "No ... warning level has been recorded" while nothing is throttled, so the
    # three values are absent. That means full speed and every CPU, not unknown. Real limits print the values.
    if "No thermal warning" in therm and "No performance warning" in therm:
        s["limit"] = 100 if s["limit"] is None else s["limit"]
        s["sched"] = 100 if s["sched"] is None else s["sched"]
        s["cpus"] = os.cpu_count() if s["cpus"] is None else s["cpus"]
    if idle:
        pct = number(r"([\d.]+)% idle", output("top", "-l", "2", "-n", "0", "-s", "1"))
        s["busy"] = 100 - pct if pct is not None else None
    return s


def hot(s):
    return any(s[k] is not None and s[k] < 100 for k in ("limit", "sched")) or bool(s["lowpower"])


def calm(performance):
    start = time.monotonic()
    while True:
        s = snapshot(performance)
        if s["pressure"] and s["pressure"] >= 4:
            raise Safety("critical memory pressure")
        busy = performance and (s["pressure"] == 2 or (s["busy"] or 0) >= 25)
        if not hot(s) and not busy:
            return s
        if time.monotonic() - start > (600 if hot(s) else 240):
            raise Safety("cooldown or idle deadline exceeded")
        time.sleep(15)


def noise(first, samples):
    reasons = set()
    for s in [first, *samples]:
        if any(v is None for v in s.values()):
            reasons.add("unknown telemetry")
        if hot(s):
            reasons.add("thermal or low power limit")
        if (s.get("busy") or 0) >= 25 or (s["pressure"] or 0) >= 2:
            reasons.add("load or pressure")
        if None not in (first["swap"], s["swap"]) and s["swap"] - first["swap"] > 300:
            reasons.add("swap growth")
        if s["power"] != first["power"] or (s["cpus"] or 0) < (first["cpus"] or 0):
            reasons.add("power or CPU availability changed")
    return sorted(reasons)


def footprint(pid):
    if sys.platform != "darwin":
        return None
    # rusage_info_v0, UUID followed by user/system/wakeups/pageins/wired/RSS/phys_footprint.
    buf = (ctypes.c_uint64 * 32)()
    if ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(pid, 0, ctypes.byref(buf)) == 0:
        return buf[9]
    return None


def usage(group, parent):
    rss = phys = 0
    known = True
    seen = False
    for line in output("ps", "-axo", "pid=,pgid=,rss=").splitlines():
        pid, pg, kb = map(int, line.split())
        if pg == group or pid == parent:
            seen |= pg == group
            rss += kb * 1024
            f = footprint(pid)
            known &= f is not None
            phys += f or 0
    if not seen:
        raise Safety("cannot account for supervised process group")
    return rss, phys if known else None


def allowance(requested, used):
    room = min(requested, LIMIT - used - GIB // 2) // 1024
    if room < 1024:
        raise Safety("insufficient launch headroom")
    return f"{room}K"


def power():
    found = re.search("drawing from '([^']+)'", output("pmset", "-g", "batt"))
    return found[1] if found else None


def supervise(args, env, log, stats):
    p = subprocess.Popen(args, start_new_session=True, env=env, stdout=log, stderr=log)
    peak, high = 0, None
    # One power reading a minute for the whole attempt: a start-only snapshot misses a charger pulled later.
    sources, next_power = {}, 0.0
    try:
        while p.poll() is None:
            if time.monotonic() >= next_power:
                source = str(power())
                sources[source] = sources.get(source, 0) + 1
                next_power = time.monotonic() + 60
            try:
                rss, phys = usage(p.pid, os.getpid())
            except Safety:
                if p.poll() is not None:
                    break
                raise
            peak = max(peak, rss)
            if phys is not None:
                high = max(high or 0, phys)
            if max(peak, high or 0) >= LIMIT - (128 << 20):
                raise Safety("group reached conservative memory threshold")
            time.sleep(0.1 if peak > 9 * GIB else 0.3)
        return p.returncode
    finally:
        stats.update(peak_group_rss_bytes=peak, peak_group_footprint_bytes=high, power_samples=sources)
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        p.wait()
