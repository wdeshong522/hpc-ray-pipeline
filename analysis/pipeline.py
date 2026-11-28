"""Summarize full-pipeline runs from results/pipe_k*/stages.tsv: end-to-end time, stage times, gaps, scaling."""
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

STAGES = ("lora", "merge", "generation", "freeze", "judging")
RUN_RE = re.compile(r"pipe_k(\d+)_n(\d+)_rep(\d+)$")
STRONG_N = 4000


def parse_stages(path):
    """Return {event: seconds} where event is 'job start', 'lora end', 'generation failed', ..."""
    marks = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            name, event, t = line.split("\t")
            marks[f"{name} {event}"] = float(t)
    return marks


def run_row(k, n, rep, marks):
    """One row per run; None if the run did not finish."""
    if "job end" not in marks or any(" failed" in m for m in marks):
        return None
    row = {"k": k, "n": n, "rep": rep, "gpus": 4 * k,
           "total_s": marks["job end"] - marks["job start"]}
    for stage in STAGES:
        row[f"{stage}_s"] = marks[f"{stage} end"] - marks[f"{stage} start"]
    row["gap_s"] = row["total_s"] - sum(row[f"{s}_s"] for s in STAGES)
    return row


def load_runs(results_dir):
    rows, skipped = [], []
    for path in sorted(Path(results_dir).glob("pipe_k*_n*_rep*/stages.tsv")):
        m = RUN_RE.match(path.parent.name)
        if not m:
            continue
        k, n, rep = map(int, m.groups())
        row = run_row(k, n, rep, parse_stages(path))
        (rows if row else skipped).append(row or path.parent.name)
    return rows, skipped


def kind(k, n):
    if n == 1000 * k:
        return "weak"
    return "strong" if n == STRONG_N else "other"


def aggregate(rows):
    """Median and min-max over repeats, one entry per (kind, k)."""
    groups = defaultdict(list)
    for r in rows:
        groups[(kind(r["k"], r["n"]), r["k"], r["n"])].append(r)
    out = {}
    for key, rs in groups.items():
        entry = {"repeats": len(rs), "gpus": rs[0]["gpus"]}
        for field in ("total_s",) + tuple(f"{s}_s" for s in STAGES) + ("gap_s",):
            vals = [r[field] for r in rs]
            entry[field] = statistics.median(vals)
            entry[field + "_min"], entry[field + "_max"] = min(vals), max(vals)
        out[key] = entry
    return out


def scaling(agg):
    """Weak: T(1)/T(K). Strong: T(1)/T(K) and that divided by K. Uses median total time."""
    rows = []
    for (kd, k, n), e in sorted(agg.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        base = next((v for (kd2, k2, _), v in agg.items() if kd2 == kd and k2 == 1), None)
        if kd == "other" or base is None:
            continue
        speedup = base["total_s"] / e["total_s"]
        eff = speedup if kd == "weak" else speedup / k
        rows.append({"kind": kd, "k": k, "n": n, "gpus": e["gpus"], "repeats": e["repeats"],
                     "total_s": e["total_s"], "min": e["total_s_min"], "max": e["total_s_max"],
                     "speedup": speedup, "efficiency": eff})
    return rows


def render(rows, skipped, agg):
    lines = ["| scaling | K | GPUs | N | repeats | end-to-end s (median, min-max) | speedup | efficiency |",
             "|---|---|---|---|---|---|---|---|"]
    for r in scaling(agg):
        speed = "-" if r["kind"] == "weak" else f"{r['speedup']:.2f}"
        lines.append(f"| {r['kind']} | {r['k']} | {r['gpus']} | {r['n']} | {r['repeats']} | "
                     f"{r['total_s']:.0f} ({r['min']:.0f}-{r['max']:.0f}) | {speed} | "
                     f"{100 * r['efficiency']:.0f}% |")
    lines += ["", "| scaling | K | N | lora | merge | generation | freeze | judging | gaps | total |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for (kd, k, n), e in sorted(agg.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        lines.append(f"| {kd} | {k} | {n} | " + " | ".join(
            f"{e[f'{s}_s']:.0f}" for s in STAGES + ("gap",)) + f" | {e['total_s']:.0f} |")
    if skipped:
        lines += ["", "Not finished (excluded): " + ", ".join(skipped)]
    return "\n".join(lines)


def main(results_dir="results"):
    rows, skipped = load_runs(results_dir)
    print(render(rows, skipped, aggregate(rows)))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results")
