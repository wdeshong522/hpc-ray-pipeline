"""Run from the repo root:  python tests/test_validate_ray.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "container"))
from validate_ray import EXPECTED_SUM, check_node_results, check_resources, transfer_rate  # noqa: E402


def test_resources():
    assert check_resources(2, 8, 2, 8) == []
    assert len(check_resources(1, 4, 2, 8)) == 2


def test_node_results():
    ok = [("a", EXPECTED_SUM), ("b", EXPECTED_SUM)]
    assert check_node_results(ok, 2) == []
    assert check_node_results([("a", EXPECTED_SUM), ("a", EXPECTED_SUM)], 2)
    assert check_node_results([("a", 1), ("b", EXPECTED_SUM)], 2)


def test_rate():
    assert transfer_rate(1024, 2.0) == 0.5
    assert sum(range(1_000_000)) == EXPECTED_SUM


if __name__ == "__main__":
    test_resources()
    test_node_results()
    test_rate()
    print("ok")
