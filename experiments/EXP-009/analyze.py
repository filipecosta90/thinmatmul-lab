#!/usr/bin/env python3
"""Turn an EXP-009 report into the headline table and prediction checks.

    python3 analyze.py REPORT.json [--all]
    python3 analyze.py REPORT.json --compact SMALLER.json

Standard library only. Prints Markdown. Negative change means faster.

Per row (K, N, B, inputs), over the default-threading processes:
  baseline   the Accelerate call (sgemm, or B sgemv calls) with the lower
             median of process medians
  time       median of process medians, microseconds
  change     median over processes of the in-process paired median change
             against that baseline
  floor      (largest - smallest) / smallest process median of the baseline
  verdict    faster: change <= -2% and |change| > floor
             slower: change > floor + 1 point
             otherwise within noise
The drop-in class is neon, mopa_t2, fmla_za and exp006_ref. mopa_pk needs
W packed at setup and is reported separately.
"""
import json
import statistics
import sys

DROP_IN = ("neon", "mopa_t2", "fmla_za", "exp006")
SHARES = {0: "0", 1: "1/8", 2: "1/4", 3: "3/8", 4: "1/2", 8: "1"}


def med(values):
    return statistics.median(values)


class Row:
    def __init__(self, key):
        self.key = key
        self.variants = {}      # name -> list of per-process dicts
        self.meta = {}

    def add(self, row):
        for v in row["variants"]:
            self.meta[v["name"]] = (v["family"], v["frac8"])
            if v["ran"] and "median_ns" in v:
                self.variants.setdefault(v["name"], []).append(v)

    def us(self, name):
        return med(v["median_ns"] for v in self.variants[name]) / 1e3

    def baseline(self):
        return min(("acc_sgemm", "acc_sgemv"), key=self.us)

    def change(self, name, base=None):
        base = base or self.baseline()
        field = "vs_sgemm_pct" if base == "acc_sgemm" else "vs_sgemv_pct"
        return med(v[field] for v in self.variants[name])

    def floor(self, name=None):
        medians = [v["median_ns"] for v in self.variants[name or self.baseline()]]
        return 100.0 * (max(medians) - min(medians)) / min(medians)

    def aa(self):
        return med(abs(v["vs_sgemm_pct"]) for v in self.variants["acc_sgemm_aa"])

    def cpu(self, name):
        return med(v["cpu_per_wall"] for v in self.variants[name])

    def verdict(self, name):
        change, floor = self.change(name), self.floor()
        if change <= -2.0 and -change > floor:
            return "faster"
        if change > floor + 1.0:
            return "slower"
        return "within noise"

    def candidates(self, families):
        return [n for n in self.variants
                if self.meta[n][0] in families and n != "neon_after_sm"]

    def best(self, families):
        names = self.candidates(families)
        return min(names, key=self.change) if names else None

    def named(self, family, frac8):
        for name, meta in self.meta.items():
            if meta == (family, frac8) and name in self.variants \
                    and name != "neon_after_sm":
                return name
        return None


def load(path):
    with open(path) as handle:
        report = json.load(handle)
    runs = report["runs"] if "runs" in report else [report]
    for run in runs:
        if not run["gate"]["passed"]:
            sys.exit("A run did not pass the correctness gate.")
    groups = {"default": {}, "single": {}}
    for run in runs:
        if not run["config"]["timing"]:
            continue
        rows = groups[run["config"]["accelerate_threads"]]
        for row in run["rows"]:
            key = (row["k"], row["n"], row["b"], row["inputs"])
            rows.setdefault(key, Row(key)).add(row)
    return report, runs, groups


def table(header, lines):
    print("| " + " | ".join(header) + " |")
    print("|" + "|".join("---" if i < 1 else "---:" for i in range(len(header))) + "|")
    for line in lines:
        print("| " + " | ".join(str(x) for x in line) + " |")
    print()


def headline(rows, show_all):
    lines = []
    for key in sorted(rows, key=lambda k: (k[3], k[0], k[1], k[2])):
        k, n, b, inputs = key
        if not show_all and k != n:
            continue
        row = rows[key]
        base = row.baseline()
        best = row.best(DROP_IN)
        packed = row.best(("mopa_pk",))
        lines.append((
            f"{b}x{k} @ {n}x{k}" + (" rot" if inputs == "rotating" else ""),
            base.replace("acc_", ""), f"{row.us(base):.2f}", best,
            f"{row.us(best):.2f}", f"{row.change(best):+.1f}%",
            f"{row.floor():.1f}%", f"{row.aa():.1f}%", row.verdict(best),
            f"{row.change(packed):+.1f}%" if packed else "n/a"))
    table(("X @ W.T shape", "baseline", "baseline µs", "best drop-in",
           "candidate µs", "paired change", "floor", "in-process A/A",
           "verdict", "best prepacked"), lines)


def counts(rows):
    tally = {"faster": 0, "within noise": 0, "slower": 0}
    reused = [r for key, r in rows.items() if key[3] == "reused"]
    for row in reused:
        tally[row.verdict(row.best(DROP_IN))] += 1
    print(f"Best drop-in candidate over {len(reused)} reused rows: "
          f"{tally['faster']} faster, {tally['within noise']} within noise, "
          f"{tally['slower']} slower.\n")
    for family in DROP_IN + ("mopa_pk",):
        faster = sum(1 for r in reused if r.candidates((family,)) and
                     r.verdict(r.best((family,))) == "faster")
        have = sum(1 for r in reused if r.candidates((family,)))
        if have:
            print(f"- `{family}`: best share is faster on {faster} of {have} rows.")
    print()


def split_table(rows):
    print("### Split sweep on squares, reused inputs\n")
    print("Paired change against the row baseline by SME2 share of the "
          "columns. Share 0 is NEON alone.\n")
    lines = []
    for key in sorted(rows):
        k, n, b, inputs = key
        if k != n or inputs != "reused" or k not in (256, 768, 2048, 4096):
            continue
        row = rows[key]
        for family in ("mopa_t2", "mopa_pk", "fmla_za"):
            cells = []
            for frac8 in (0, 1, 2, 3, 4, 8):
                name = "neon" if frac8 == 0 else row.named(family, frac8)
                cells.append(f"{row.change(name):+.1f}%" if name else "declined")
            lines.append((f"{k} B={b}", family, *cells, f"{row.floor():.1f}%"))
    table(("square", "family", *[SHARES[f] for f in (0, 1, 2, 3, 4, 8)],
           "floor"), lines)


def entry_exit(runs):
    print("### Streaming entry and exit in isolation\n")
    cases = {}
    for run in runs:
        for case in run["entry_exit"]["cases"]:
            cases.setdefault(case["name"], []).append(case)
    if not cases:
        print("No isolated timing in this report.\n")
        return {}
    lines = [(name, f"{med(c['median_ns'] for c in group):.1f}",
              f"{min(c['min_ns'] for c in group):.1f}",
              f"{max(c['p95_ns'] for c in group):.1f}")
             for name, group in cases.items()]
    table(("case", "median ns", "min ns", "worst p95 ns"), lines)
    first = [r["entry_exit"]["first_streaming_entry_ns"] for r in runs]
    if max(first) >= 0:
        print(f"First streaming entry of a process: median {med(first):.0f} ns.\n")
    return {name: med(c["median_ns"] for c in group)
            for name, group in cases.items()}


def predictions(rows, iso, selected):
    print("### Predictions\n")
    reused = {key[:3]: row for key, row in rows.items() if key[3] == "reused"}
    out = []

    def say(pid, state, detail):
        out.append((pid, state, detail))

    passing = sum(1 for r in reused.values() if r.verdict("neon") == "faster")
    share = 100.0 * passing / max(1, len(reused))
    if not selected:
        say("P0b", "falsified" if share > 10 else "held",
            f"NEON faster than Accelerate on {passing} of {len(reused)} rows "
            f"({share:.0f}%).")
        for pid in ("P1", "P2", "P3", "P4", "P5", "P6", "P7"):
            say(pid, "not testable", "SME2 declined on this host.")
        table(("ID", "state", "evidence"), out)
        return
    squares = [k for k in (768, 1024, 2048, 4096) if (k, k, 1) in reused]
    row = reused[(768, 768, 2)]

    def p1():
        d, f = row.change("exp006_ref"), row.floor()
        state = "held" if d <= -15 and -d > f else (
            "falsified" if d > -10 or -d <= f else "inconclusive")
        say("P1", state, f"exp006_ref change {d:+.1f}%, floor {f:.1f}%.")

    def p2():
        t = {f8: row.us(row.named("mopa_t2", f8)) for f8 in (1, 2, 3, 4, 8)}
        t[0] = row.us("neon")
        inner = min(t[f8] for f8 in (1, 2, 3, 4))
        ends = min(t[0], t[8])
        gain, f = 100.0 * (1 - inner / ends), row.floor()
        say("P2", "held" if gain > f else "falsified",
            f"best interior share {gain:+.1f}% faster than the better "
            f"endpoint, floor {f:.1f}%. Share 0: {t[0]:.2f} µs, "
            f"share 1: {t[8]:.2f} µs, best interior: {inner:.2f} µs.")

    def best_share(r):
        names = r.candidates(("neon", "mopa_t2", "fmla_za"))
        return r.meta[min(names, key=r.us)][1]

    def p3():
        shares = {b: med(best_share(reused[(k, k, b)]) for k in squares)
                  for b in (1, 2, 4, 8)}
        mono = all(shares[a] <= shares[b] for a, b in ((1, 2), (2, 4), (4, 8)))
        gains8 = [100.0 * (1 - reused[(k, k, 8)].us(reused[(k, k, 8)].named(
            "mopa_t2", 8)) / reused[(k, k, 8)].us("neon")) for k in squares]
        b1 = [reused[(k, k, 1)] for k in (256, 512, 768, 1024, 2048, 4096)
              if (k, k, 1) in reused]
        b1 = sum(1 for r in b1 if r.verdict(r.best(DROP_IN)) == "faster")
        state = "held" if mono and min(gains8) >= 25 and b1 <= 1 else (
            "falsified" if not mono or min(gains8) < 10 or b1 >= 3
            else "inconclusive")
        say("P3", state, "median best share in eighths by B: "
            + ", ".join(f"B={b}: {shares[b]:g}" for b in shares)
            + ". B=8 mopa_t2 share 1 against NEON: "
            + ", ".join(f"{g:+.0f}%" for g in gains8)
            + f" faster. B=1 squares passing: {b1}.")

    def ratio(family, k, b):
        r = reused[(k, k, b)]
        return 100.0 * (1 - r.us(r.named(family, 8)) /
                        r.us(r.named("mopa_t2", 8)))

    def p4():
        pk = [ratio("mopa_pk", k, b) for k in squares for b in (1, 2, 4, 8)]
        lo = med(ratio("fmla_za", k, b) for k in squares for b in (1, 2))
        hi = med(ratio("fmla_za", k, 8) for k in squares)
        state = "held" if min(pk) >= 15 and lo > 0 and hi < 0 else (
            "falsified" if med(pk) < 5 or (lo < 0 and hi > 0)
            else "inconclusive")
        say("P4", state, f"mopa_pk against mopa_t2 at share 1: minimum "
            f"{min(pk):+.0f}%, median {med(pk):+.0f}% faster. fmla_za "
            f"against mopa_t2: {lo:+.0f}% at B<=2, {hi:+.0f}% at B=8.")

    def p5():
        pairs = [(reused[(768, 768, b)], reused[(4096, 4096, b)])
                 for b in (1, 2, 4, 8)]
        d = [(a.change(a.best(DROP_IN)), z.change(z.best(DROP_IN)))
             for a, z in pairs]
        last = reused[(4096, 4096, 8)]
        held = all(z > a and z > -10 for a, z in d)
        say("P5", "held" if held else "falsified",
            "best drop-in change at 768 then 4096 by B: "
            + ", ".join(f"{a:+.1f}% / {z:+.1f}%" for a, z in d)
            + f". Accelerate CPU per wall at 4096, B=8: "
            f"{last.cpu(last.baseline()):.2f}.")

    def p6():
        cost = iso["sm_za_entry_exit"] - iso["plain_call"]
        worst = max(r.change("neon_after_sm") - r.change("neon") - r.floor()
                    for key, r in reused.items() if key[0] == key[1])
        state = "held" if cost < 1000 and worst <= 1 else (
            "falsified" if cost > 2000 or worst > 2 else "inconclusive")
        say("P6", state, f"entry and exit with ZA: {cost:.0f} ns over a plain "
            f"call. Worst NEON slowdown after streaming exit, beyond the "
            f"floor: {worst:+.1f} points.")

    def p7():
        rot = rows[(768, 768, 2, "rotating")]
        a, z = row.change(row.best(DROP_IN)), rot.change(rot.best(DROP_IN))
        say("P7", "held" if z > a else (
            "falsified" if a - z > rot.floor() else "inconclusive"),
            f"best drop-in change reused {a:+.1f}%, rotating {z:+.1f}%, "
            f"rotating floor {rot.floor():.1f}%.")

    for index, check in enumerate((p1, p2, p3, p4, p5, p6, p7), 1):
        try:
            check()
        except (KeyError, ValueError, statistics.StatisticsError):
            say(f"P{index}", "not testable",
                "a required shape or variant is missing from this report.")
    table(("ID", "state", "evidence"), out)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 1 + ("--compact" in sys.argv):
        sys.exit(__doc__)
    report, runs, groups = load(args[0])
    if "--compact" in sys.argv:
        # Same report without the per-round samples and without the
        # stubs of declined variants. This script reads neither, so the
        # compact file reproduces every table. Each run's gate still
        # counts the declines.
        report["compact"] = True
        for run in runs:
            for row in run["rows"]:
                row["variants"] = [v for v in row["variants"] if v["ran"]]
                for variant in row["variants"]:
                    variant.pop("samples_ns", None)
        with open(args[1], "x") as handle:
            json.dump(report, handle, separators=(",", ":"))
            handle.write("\n")
        return
    rows = groups["default"]
    if not rows:
        sys.exit("The report has no timed default-threading process.")
    host, gate = runs[0]["host"], runs[0]["gate"]
    selected = all(r["sme2_kernels_selected"] for r in runs)
    processes = len(next(iter(rows.values())).variants["acc_sgemm"])
    print(f"## EXP-009 on {host['cpu']}, macOS {host['macos']}\n")
    print(f"- SME2 kernels selected: **{'yes' if selected else 'no'}**"
          + ("." if selected else f" ({runs[0]['decline_reason']})."))
    print(f"- Correctness gate passed in all {len(runs)} processes. Per "
          f"process: {gate['variant_checks']} variant checks, "
          f"{gate['declined_without_store']} declines without a store, "
          f"maximum error {gate['max_scaled_err']:.2e} relative to sum|x w| "
          f"and {gate['max_rel_err']:.2e} relative to |reference|, scalar "
          f"model mismatches {gate['model_mismatches']} of "
          f"{gate['model_checks']}.")
    print(f"- {processes} default-threading processes, "
          f"{runs[0]['config']['rounds']} interleaved rounds each.")
    if processes < 5:
        print("- **Fewer than five processes: the floor does not meet the "
              "protocol.**")
    print()
    print("### Headline" + ("" if "--all" in sys.argv else
                            ", squares only (use --all for every row)") + "\n")
    headline(rows, "--all" in sys.argv)
    counts(rows)
    if selected:
        split_table(rows)
    iso = entry_exit(runs)
    predictions(rows, iso, selected)
    if groups["single"]:
        print("### Control: single-threaded Accelerate, one process\n")
        print("No noise floor is available for this control.\n")
        lines = []
        for key in sorted(groups["single"]):
            k, n, b, inputs = key
            if k != n or inputs != "reused":
                continue
            one, many = groups["single"][key], rows[key]
            best = one.best(DROP_IN)
            lines.append((f"{b}x{k} @ {n}x{k}", f"{many.us(many.baseline()):.2f}",
                          f"{one.us(one.baseline()):.2f}", best,
                          f"{one.change(best):+.1f}%"))
        table(("X @ W.T shape", "default baseline µs", "single baseline µs",
               "best drop-in", "paired change"), lines)


if __name__ == "__main__":
    main()
