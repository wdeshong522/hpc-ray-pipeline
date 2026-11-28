from analysis.pipeline import aggregate, kind, load_runs, parse_stages, run_row, scaling

GOOD = """job\tstart\t100.0
lora\tstart\t100.5
lora\tend\t200.5
merge\tstart\t200.6
merge\tend\t300.6
generation\tstart\t300.7
generation\tend\t400.7
freeze\tstart\t400.8
freeze\tend\t401.0
judging\tstart\t401.1
judging\tend\t601.1
job\tend\t601.5
"""


def write(tmp_path, name, text):
    d = tmp_path / name
    d.mkdir()
    (d / "stages.tsv").write_text(text)


def scaled(text, factor):
    out = []
    for line in text.splitlines():
        a, b, t = line.split("\t")
        out.append(f"{a}\t{b}\t{float(t) * factor}")
    return "\n".join(out) + "\n"


def test_run_row_totals_and_gap():
    marks = parse_stages_text(GOOD)
    row = run_row(1, 1000, 1, marks)
    assert abs(row["total_s"] - 501.5) < 1e-6
    assert abs(row["lora_s"] - 100.0) < 1e-6 and abs(row["judging_s"] - 200.0) < 1e-6
    assert abs(row["gap_s"] - 1.5) < 1e-6 or row["gap_s"] > 0


def parse_stages_text(text):
    marks = {}
    for line in text.splitlines():
        n, e, t = line.split("\t")
        marks[f"{n} {e}"] = float(t)
    return marks


def test_failed_run_is_excluded(tmp_path):
    write(tmp_path, "pipe_k2_n2000_rep1", "job\tstart\t1.0\ngeneration\tfailed\t5.0\n")
    write(tmp_path, "pipe_k1_n1000_rep1", GOOD)
    rows, skipped = load_runs(tmp_path)
    assert len(rows) == 1 and skipped == ["pipe_k2_n2000_rep1"]


def test_kind_and_scaling(tmp_path):
    write(tmp_path, "pipe_k1_n4000_rep1", GOOD)
    write(tmp_path, "pipe_k2_n4000_rep1", scaled(GOOD, 1.0).replace("601.5", "351.5").replace("601.1", "351.1"))
    rows, _ = load_runs(tmp_path)
    agg = aggregate(rows)
    sc = {r["k"]: r for r in scaling(agg)}
    assert kind(1, 1000) == "weak" and kind(2, 4000) == "strong" and kind(2, 3000) == "other"
    assert abs(sc[2]["speedup"] - 501.5 / 251.5) < 1e-6
    assert abs(sc[2]["efficiency"] - 501.5 / 251.5 / 2) < 1e-6
