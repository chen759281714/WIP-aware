"""Decode frozen fixed schedules and retain traceable raw outcomes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from random import Random

from experiments.validate_shortage_objective import stable_seed
from research.shortage_validity.states import event_area, machine_states
from src.solution.decoder import StageBufferWIPScheduler
from src.solution.encoder import Encoder
from .freeze import HERE, ROOT, SEED, read, sha

RAW = HERE / "results/raw"


def evaluate(row, indices):
    path = ROOT / row["path"]
    if sha(path) != row["sha256"]:
        raise ValueError(f"Frozen instance changed: {path}")
    data = read(path)
    ops, buffers = data["operations"], data["buffers"]
    decoder = StageBufferWIPScheduler(ops, buffers)
    output = []
    for index in indices:
        seed = stable_seed(SEED, row["candidate"], index, "schedule")
        encoder = Encoder(ops, rng=Random(seed))
        os = encoder.generate_random_os()
        ms = encoder.generate_random_ms()
        encoding_hash = hashlib.sha256(json.dumps([os, ms]).encode()).hexdigest()
        result = dict(index=index, seed=seed, os=os, ms=ms, encoding_sha256=encoding_hash)
        try:
            makespan, schedule, trace = decoder.decode(os, encoder.build_ms_map(ms))
        except (ValueError, RuntimeError) as exc:
            output.append(dict(**result, failure=f"{type(exc).__name__}: {exc}"))
            continue

        areas = event_area(ops, buffers, trace, makespan)
        formal = decoder.analyze(schedule, trace, makespan)
        levels = [sum(a["area"][i] for a in areas.values()) for i in range(3)]
        zero = 0
        duration = 0
        for bid, area in areas.items():
            assert area["area"][1] == formal["shortage"]["per_buffer_shortage_area"][bid]
            duration += max(0, area["end"] - area["start"])
            events = {0: len(set(buffers[bid].get("init_content") or []))}
            events.update((t, level) for t, level, _, _ in trace[bid])
            times = sorted(set(events) | {makespan})
            empty = sum(max(0, min(right, area["end"]) - max(left, area["start"]))
                        for left, right in zip(times, times[1:]) if events[left] == 0)
            if area["thresholds"][1] == 1:
                assert empty == area["area"][1]
            zero += empty
        states, _ = machine_states(ops, buffers, schedule, trace, makespan)
        assert states["blocking"] == formal["blocking"]["total_blocking_time"]
        output.append(dict(**result, makespan=makespan, s25=levels[0], s33=levels[1],
                           s50=levels[2], empty=zero, window=duration, **states, trace=trace))
    return output


def output_path(row):
    return RAW / f"{row['group']}_{row['candidate']}.json.gz"


def run_one(row):
    path = output_path(row)
    result = evaluate(row, range(30))
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        with gzip.GzipFile(fileobj=stream, filename="", mode="wb", compresslevel=1, mtime=0) as archive:
            archive.write(json.dumps(dict(instance=row, schedules=result), separators=(",", ":")).encode())
    temporary.replace(path)
    return sum("failure" in r for r in result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    manifest = HERE / "sample_manifest.json"
    assert sha(manifest) == (HERE / "sample_manifest.sha256").read_text().strip()
    rows = read(manifest)["samples"]
    if args.smoke:
        for row in (rows[0], rows[1], rows[-1]):
            first = evaluate(row, range(2))
            assert first == evaluate(row, range(2))
            assert all("failure" not in result for result in first)
        print("Smoke passed", flush=True)
        return
    RAW.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        failures = 0
        for count, failed in enumerate(pool.map(run_one, rows), start=1):
            failures += failed
            if count % 12 == 0:
                print(f"{count}/{len(rows)}, decode failures={failures}", flush=True)


if __name__ == "__main__":
    main()
