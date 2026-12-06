"""Check a running Ray cluster: resources, a task on every node, and a node-to-node object transfer.

    python validate_ray.py --address HOST:PORT --expect-nodes 2 --expect-gpus 8

Exit status 0 means every check passed.
"""
import argparse
import sys
import time

EXPECTED_SUM = 499_999_500_000


def check_resources(alive_nodes, gpus, expect_nodes, expect_gpus):
    problems = []
    if alive_nodes != expect_nodes:
        problems.append(f"nodes: found {alive_nodes}, expected {expect_nodes}")
    if gpus != expect_gpus:
        problems.append(f"GPUs: found {gpus}, expected {expect_gpus}")
    return problems


def check_node_results(results, expect_nodes):
    problems = []
    hosts = {host for host, _ in results}
    if len(hosts) != expect_nodes:
        problems.append(f"tasks ran on {len(hosts)} distinct hosts, expected {expect_nodes}")
    for host, total in results:
        if total != EXPECTED_SUM:
            problems.append(f"{host}: sum was {total}, expected {EXPECTED_SUM}")
    return problems


def transfer_rate(megabytes, seconds):
    return megabytes / 1024 / seconds


def run(args):
    import numpy as np
    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    ray.init(address=args.address)
    nodes = [n for n in ray.nodes() if n["Alive"]]
    resources = ray.cluster_resources()
    problems = check_resources(len(nodes), int(resources.get("GPU", 0)), args.expect_nodes, args.expect_gpus)
    print(f"cluster: {len(nodes)} nodes, resources {dict(resources)}")

    def on(node):
        return NodeAffinitySchedulingStrategy(node_id=node["NodeID"], soft=False)

    @ray.remote(num_cpus=1)
    def probe():
        import socket
        return socket.gethostname(), sum(range(1_000_000))

    @ray.remote(num_cpus=1)
    def make(megabytes):
        return np.ones(megabytes * 1024 * 1024 // 4, dtype=np.float32)

    @ray.remote(num_cpus=1)
    def consume(array):
        return float(array.sum())

    results = ray.get([probe.options(scheduling_strategy=on(n)).remote() for n in nodes])
    for host, total in results:
        print(f"task on {host}: sum={total}")
    problems += check_node_results(results, args.expect_nodes)

    if len(nodes) > 1:
        want = float(args.transfer_mb * 1024 * 1024 // 4)
        for src, dst in zip(nodes, nodes[1:] + nodes[:1]):
            if src is dst:
                continue
            ref = make.options(scheduling_strategy=on(src)).remote(args.transfer_mb)
            ray.wait([ref], fetch_local=False)
            start = time.perf_counter()
            got = ray.get(consume.options(scheduling_strategy=on(dst)).remote(ref))
            seconds = time.perf_counter() - start
            rate = transfer_rate(args.transfer_mb, seconds)
            print(f"object transfer {src['NodeManagerHostname']} -> {dst['NodeManagerHostname']}: "
                  f"{args.transfer_mb} MB in {seconds:.2f} s ({rate:.2f} GB/s incl. scheduling), checksum {got}")
            if got != want:
                problems.append(f"transfer checksum {got}, expected {want}")
    else:
        print("single node: object transfer check skipped")

    ray.shutdown()
    for p in problems:
        print("FAIL:", p)
    print("PASS" if not problems else "FAILED")
    return 0 if not problems else 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--address", default="auto")
    p.add_argument("--expect-nodes", type=int, required=True)
    p.add_argument("--expect-gpus", type=int, default=0)
    p.add_argument("--transfer-mb", type=int, default=512)
    sys.exit(run(p.parse_args()))


if __name__ == "__main__":
    main()
