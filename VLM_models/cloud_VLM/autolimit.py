"""--autolimit: keep a `claude -p` run inside the subscription usage windows (5 hour + weekly).

Every `claude -p` answer carries the current utilization of both windows (0..1) and their reset
times, so no extra request is needed to "ask for the usage". The limiter

  1. runs WARMUP tests and takes the first reading (the first calls fill the prompt cache and cost
     more than the rest),
  2. runs CALIBRATE more tests and takes a second reading -> usage per test = difference / tests,
  3. calculates how many tests still fit into every window while `safety` of the window (default
     10 percentage points) stays unused, and runs only that many (at most `recalc` per chunk),
  4. re-measures after every chunk, so the rate is recalculated at least every `recalc` tests,
  5. when nothing fits it sleeps until the limiting window resets and continues.

Utilization is only reported in whole percent, so a rate from few tests is rounded up to at least
1 percentage point (conservative). Readings are only compared inside the same window (same
resetsAt), so a window reset in the middle never produces a negative usage."""
import math
import time
from datetime import datetime

WINDOWS = ("five_hour", "seven_day")
LABEL = {"five_hour": "5h", "seven_day": "7d"}
WARMUP = 5        # tests before the baseline reading
CALIBRATE = 5     # tests between baseline and first rate
QUANT = 0.01      # utilization resolution (1 percentage point)
RESET_MARGIN_S = 60


def _key(resets):
    return None if resets is None else int(resets) // 60


def _clock_text(ts, now):
    d = datetime.fromtimestamp(ts)
    return d.strftime("%H:%M") if abs(ts - now) < 20 * 3600 else d.strftime("%a %d %b %H:%M")


class AutoLimiter:
    def __init__(self, safety=0.1, recalc=100, max_wait_s=6 * 3600, log=print,
                 clock=time.time, sleep=time.sleep):
        self.safety = min(max(float(safety), 0.0), 0.9)   # share of each window left unused
        self.recalc = max(int(recalc), CALIBRATE)
        self.max_wait_s, self.log, self.clock, self.sleep = max_wait_s, log, clock, sleep
        self.n = 0                                  # tests with a usage reading
        self.latest = {}                            # window -> {util, resets, key, rejected}
        self.prev = {}                              # window -> (key, util, n) at the last mark()
        self.segs = {w: [] for w in WINDOWS}        # (tests, utilization increase) inside one window
        self.history = []                           # one entry per mark(), stored in test.json

    # ---- measuring ---------------------------------------------------------------------
    def record(self, limits):
        """Feed the `limits` of one finished call ({window: {utilization, resetsAt, status}})."""
        if not limits:
            return
        self.n += 1
        for w, info in limits.items():
            if w not in WINDOWS or info.get("utilization") is None:
                continue
            util, resets = float(info["utilization"]), info.get("resetsAt")
            rejected = info.get("status") == "rejected"
            cur = self.latest.get(w)
            if cur and cur["key"] == _key(resets):
                util = max(util, cur["util"])       # calls of one window can finish out of order
                rejected = rejected or cur["rejected"]
            self.latest[w] = {"util": 1.0 if rejected else util, "resets": resets,
                              "key": _key(resets), "rejected": rejected}

    def mark(self):
        """Call after a chunk: the readings become the new baseline for the usage-per-test rate."""
        for w, cur in self.latest.items():
            if cur["rejected"]:
                continue
            prev = self.prev.get(w)
            if prev and prev[0] == cur["key"] and prev[2] >= WARMUP and self.n > prev[2]:
                self.segs[w].append((self.n - prev[2], max(cur["util"] - prev[1], 0.0)))
            self.prev[w] = (cur["key"], cur["util"], self.n)
        self.history.append({
            "tests": self.n, "at": datetime.now().isoformat(timespec="seconds"),
            **{w: {"utilization": self.eff(w), "per_test": self.rate(w)} for w in self.latest},
            "room": self.room()})

    def rate(self, w):
        """Utilization per test over the most recent >= `recalc` tests (or all there are), None
        until CALIBRATE tests have been measured."""
        dn = du = 0
        for n, u in reversed(self.segs[w]):
            dn, du = dn + n, du + u
            if dn >= self.recalc:
                break
        return max(du, QUANT) / dn if dn >= CALIBRATE else None

    def eff(self, w):
        """Current utilization; a window whose reset time has passed counts as empty."""
        cur = self.latest[w]
        return 0.0 if cur["resets"] and self.clock() >= cur["resets"] else cur["util"]

    def calibrated(self):
        return self.rate("five_hour") is not None

    def room(self):
        """Tests that still fit into every window while `safety` of it stays free. None before calibration."""
        rooms = [self._room_of(w) for w in self.latest if self.rate(w)]
        return min(rooms) if self.calibrated() and rooms else None

    def _room_of(self, w):
        r = self.rate(w)
        return None if not r else max(0, math.floor((1 - self.safety - self.eff(w)) / r))

    def hit_limit(self):
        """The CLI reported a rejected request. False when we cannot tell when it resets."""
        if not any(c["rejected"] for c in self.latest.values()) and "five_hour" in self.latest:
            self.latest["five_hour"].update(util=1.0, rejected=True)
        return any(c["rejected"] and c["resets"] for c in self.latest.values())

    # ---- planning ----------------------------------------------------------------------
    def _cap(self):
        if self.n < WARMUP:
            return WARMUP - self.n
        done = sum(n for n, _ in self.segs["five_hour"])
        return CALIBRATE - done if done < CALIBRATE else self.recalc

    def next_chunk(self, remaining):
        """How many tests to start now (waits for a window reset if none fit). 0 = stop."""
        while True:
            cap = min(self._cap(), remaining)
            if not self.latest:
                return cap
            if self.calibrated():
                room = self.room()
                if room is None or room >= 1:
                    return cap if room is None else min(room, cap)
            elif all(self.eff(w) < 1 - self.safety for w in self.latest):
                return cap
            if not self._wait():
                return 0

    def _binding(self):
        out = []
        for w in self.latest:
            room = self._room_of(w)
            if (room is not None and room < 1) or (room is None and self.eff(w) >= 1 - self.safety) \
                    or self.latest[w]["rejected"]:
                out.append(w)
        return out

    def _wait(self):
        now = self.clock()
        binding = self._binding()
        resets = [self.latest[w]["resets"] for w in binding if (self.latest[w]["resets"] or 0) > now]
        if not resets:
            self.log("[autolimit] no test fits and the reset time is unknown - stopping.")
            return False
        until = max(resets) + RESET_MARGIN_S
        names = "+".join(LABEL[w] for w in binding)
        if until - now > self.max_wait_s:
            self.log(f"[autolimit] {names} window is full until {_clock_text(until, now)} "
                     f"({(until - now) / 3600:.1f} h, more than the allowed {self.max_wait_s / 3600:g} h) - "
                     "stopping. Rerun the same command later to resume.")
            return False
        self.log(f"[autolimit] {names} window is full - waiting until {_clock_text(until, now)} "
                 f"({(until - now) / 60:.0f} min). Ctrl+C stops; rerun the same command to resume.")
        last_beat = now
        while self.clock() < until:
            self.sleep(min(30, max(until - self.clock(), 0.1)))
            if self.clock() - last_beat >= 1800 and self.clock() < until:
                last_beat = self.clock()
                self.log(f"[autolimit] still waiting, {(until - self.clock()) / 60:.0f} min left")
        self.log("[autolimit] window reset - continuing.")
        return True

    def finish_in(self, remaining, per_test_s):
        """Estimated seconds until `remaining` tests are done, including the pauses for the 5h window.
        None when the weekly window runs out first (the run stops there instead of waiting)."""
        run = remaining * per_test_s
        room, rate = self.room(), self.rate("five_hour")
        if room is None or room >= remaining or not rate:
            return run
        if "seven_day" in self.latest and (self._room_of("seven_day") or 0) < remaining:
            return None
        now, resets = self.clock(), self.latest["five_hour"]["resets"]
        if not resets or resets <= now:
            return run
        per_window = max(1, math.floor((1 - self.safety) / rate))
        waits = math.ceil((remaining - room) / per_window)   # windows that have to reset
        tail = remaining - room - (waits - 1) * per_window   # tests in the last window
        return resets + (waits - 1) * 5 * 3600 + RESET_MARGIN_S - now + tail * per_test_s

    # ---- reporting ---------------------------------------------------------------------
    def describe(self):
        now, parts = self.clock(), []
        for w in self.latest:
            cur, r = self.latest[w], self.rate(w)
            s = f"{LABEL[w]} {100 * self.eff(w):.0f}%"
            if cur["resets"]:
                s += f" (resets {_clock_text(cur['resets'], now)})"
            if r:
                s += f", {100 * r:.2f}%/test"
            parts.append(s)
        room = self.room()
        tail = (f" -> room for ~{room} more tests (keeping {100 * self.safety:.0f}% of each window free)" if room is not None
                else " -> calibrating")
        return "[autolimit] " + "; ".join(parts) + tail
