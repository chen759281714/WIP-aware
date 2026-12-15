"""Audit archive availability and evaluate fixed encodings without optimization."""
import csv
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from random import Random

from experiments.validate_shortage_objective import stable_seed
from research.crossover_extended import run as extended
from research.wip_shortage_design_audit.analyze import inventory
from src.solution.decoder import StageBufferWIPScheduler
from src.solution.encoder import Encoder
from .states import event_area, machine_states

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
RANDOM_MASTER = 20260921
STRESS_MASTER = 20261126
TYPICAL = {extended.INSTANCES[i] for i in (0, 6, 10, 14)}


def save(name, data):
    path = OUT / (name + ".json")
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def scenario_plan(instance, operations):
    upstream = sorted((job, index) for job, ops in operations.items()
                      for index, op in enumerate(ops) if op.get("buffer_out") is not None)
    assert upstream
    result = []
    for index in range(8):
        seed = stable_seed(STRESS_MASTER, instance, index, "shortage_stress")
        selected = sorted(Random(seed).sample(upstream, (len(upstream) + 9) // 10))
        result.append(dict(id=index, seed=seed, eligible=len(upstream), operations=selected))
    return result


def perturb(operations, scenario):
    modified = deepcopy(operations)
    for job, index in scenario["operations"]:
        machines = modified[job][index]["machines"]
        for machine, duration in machines.items():
            assert int(duration) == duration
            machines[machine] = (6 * int(duration) + 4) // 5
    return modified


def decode(operations, buffers, os, ms):
    decoder = StageBufferWIPScheduler(operations, buffers)
    return decoder, decoder.decode(os, ms)


def measure(operations, buffers, decoder, decoded, detailed=False):
    makespan, schedule, trace = decoded
    by_buffer = event_area(operations, buffers, trace, makespan)
    scores = [sum(b["area"][i] for b in by_buffer.values()) for i in range(3)]
    official = decoder.analyze(schedule, trace, makespan)
    assert scores[1] == official["shortage"]["total_shortage_area"]
    for bid, b in by_buffer.items():
        assert b["area"][1] == official["shortage"]["per_buffer_shortage_area"][bid]
    metrics, timeline = machine_states(operations, buffers, schedule, trace, makespan)
    assert metrics["blocking"] == official["blocking"]["total_blocking_time"]
    assert metrics["processing"] == sum(official["machines"]["per_machine_busy_time"].values())
    metrics.update(makespan=makespan, s25=scores[0], s33=scores[1], s50=scores[2],
                   active_window=sum(max(0, b["end"] - b["start"]) for b in by_buffer.values()),
                   buffers=by_buffer)
    if detailed:
        metrics.update(timeline=timeline, trace=trace, schedule=schedule)
    return metrics


def archives(config):
    rows = []
    for instance in extended.INSTANCES:
        for algorithm in ("Original Full", "V5-XAC", "SPEA2"):
            for seed in extended.SEEDS:
                if algorithm == "V5-XAC":
                    record, sources = extended.load_research(instance, seed, algorithm)
                    front = record["archive"]
                else:
                    record, sources = extended.load_formal(instance, seed, algorithm, config)
                    front = record["final_archive"]
                if any(len(point) != 2 or not all(isinstance(x, (int, float)) for x in point)
                       for point in front):
                    raise ValueError("Unrecognized archive format")
                rows.append(dict(instance=instance, algorithm=algorithm, seed=seed,
                                 points=len(front), numerator_sampled=0, archive_has_os_ms=False,
                                 missing_reason="Native final archive stores objectives only",
                                 sources=[dict(path=s["path"], file_sha256=s["file_sha256"]) for s in sources]))
        print("Archive records checked", instance, flush=True)
    return rows


def main():
    config = extended.configuration()
    source = extended.ROOT / "experiments/results/shortage_validation/solution_samples.csv"
    with source.open() as stream:
        historical = {(r["instance_id"], int(r["sample_index"])): r for r in csv.DictReader(stream)}
    inputs = {instance: extended.formal.validate_instance(Path(config["instance_dir"]) / (instance + ".json"))
              for instance in extended.INSTANCES}
    scenarios = {i: scenario_plan(i, d["operations"]) for i, d in inputs.items()}
    save("scenarios", scenarios)
    audit = archives(config)
    save("archive_availability", audit)

    base_rows, stress_rows, manifest, typical, replay = [], [], [], {}, []
    for instance, data in inputs.items():
        operations, buffers = data["operations"], data["buffers"]
        labels = extended.formal.dimensions(instance)
        seed = stable_seed(RANDOM_MASTER, instance, "shortage_objective_validation")
        encoder = Encoder(operations, rng=Random(seed))
        for index in range(10):
            os = encoder.generate_random_os()
            ms_list = encoder.generate_random_ms()
            ms = encoder.build_ms_map(ms_list)
            identity = dict(instance=instance, **labels, source="fixed_random", index=index)
            manifest.append(dict(**identity, generator_seed=seed, os=os, ms=ms_list))
            snapshot = (tuple(os), dict(ms))
            decoder, decoded = decode(operations, buffers, os, ms)
            _, repeated = decode(deepcopy(operations), deepcopy(buffers), os, ms)
            assert decoded == repeated
            details = instance in TYPICAL and index == 0
            metrics = measure(operations, buffers, decoder, decoded, detailed=details)
            reference = historical[instance, index]
            historical_point = [float(reference[key]) for key in ("makespan", "shortage_total")]
            current_point = [metrics["makespan"], metrics["s33"]]
            replay.append(dict(**identity, historical=historical_point, current=current_point,
                               matches=historical_point == current_point))
            if details:
                typical[instance] = {key: metrics.pop(key) for key in ("timeline", "trace", "schedule")}
            base_rows.append(dict(**identity, **metrics))

            if index in (0, 1):
                for scenario in scenarios[instance]:
                    changed = perturb(operations, scenario)
                    decoder, disturbed = decode(changed, buffers, os, ms)
                    response = measure(changed, buffers, decoder, disturbed)
                    deltas = {key: response[key] - value for key, value in metrics.items()
                              if isinstance(value, (int, float))}
                    relative = {key: delta / metrics[key] if metrics[key] else None
                                for key, delta in deltas.items()}
                    stress_rows.append(dict(**identity, scenario=scenario["id"], metrics=response,
                                            delta=deltas, relative=relative))
                    assert (tuple(os), ms) == snapshot
        print("Decoded", instance, flush=True)
    for name, records in (("sample_manifest", manifest), ("baseline", base_rows),
                          ("perturbations", stress_rows), ("typical", typical), ("replay", replay)):
        save(name, records)

    before = json.loads((OUT / "protected_before.json").read_text())
    after = inventory()
    for file in (extended.ROOT / "research/wip_shortage_design_audit").glob("*"):
        if file.is_file():
            after[str(file.relative_to(extended.ROOT))] = hashlib.sha256(file.read_bytes()).hexdigest()
    changed_files = sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))
    save("protection", dict(files=len(before), changed=changed_files))
    if changed_files:
        raise ValueError(f"Protected files changed: {changed_files}")


if __name__ == "__main__":
    main()
