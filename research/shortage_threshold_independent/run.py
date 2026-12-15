"""Sample independent encodings and evaluate all references on one trace."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import gzip
import hashlib
import json
from random import Random

from experiments.validate_shortage_objective import stable_seed
from research.shortage_paper_evidence.component_analysis.analyze import integrate, intervals
from research.shortage_validity.states import event_area
from src.solution.decoder import StageBufferWIPScheduler
from src.solution.encoder import Encoder
from .freeze import HERE, MANIFEST, ROOT, SEED, physical, read, sha

RAW = HERE / "results/raw"


def measure(decoder, ops, buffers, makespan, schedule, trace):
    areas = event_area(ops, buffers, trace, makespan)
    official = decoder.analyze(schedule, trace, makespan)["shortage"]
    components = {}
    for bid, area in areas.items():
        definition = buffers[bid]
        parts = integrate(intervals([list(event) for event in trace[bid]],
                                    definition.get("init_content") or [],
                                    definition["capacity"], makespan),
                          area["start"], area["end"], area["thresholds"][1])
        assert parts["s0"] + parts["plus"] == parts["area"] == area["area"][1]
        assert parts["area"] == official["per_buffer_shortage_area"][bid]
        assert area["thresholds"][1] != 1 or parts["plus"] == 0
        components[bid] = dict(**parts, thresholds=area["thresholds"],
                               areas=area["area"], capacity=area["capacity"],
                               start=area["start"], end=area["end"])
    assert sum(p["area"] for p in components.values()) == official["total_shortage_area"]
    return components


def evaluate(instance, count):
    path = ROOT / instance["path"]
    assert sha(path) == instance["file_sha256"]
    data = read(path)
    assert physical(data) == instance["physical_sha256"]
    operations, buffers = data["operations"], data["buffers"]
    decoder = StageBufferWIPScheduler(operations, buffers)
    seen = {}
    results = []
    for index in range(count):
        seed = stable_seed(SEED,instance["physical_sha256"],index,"threshold_independent_schedule")
        encoder = Encoder(operations,rng=Random(seed))
        os,ms = encoder.generate_random_os(),encoder.generate_random_ms()
        key = hashlib.sha256(json.dumps([os,ms],separators=(",",":")).encode()).hexdigest()
        row = dict(index=index,seed=seed,os=os,ms=ms,encoding_sha256=key,duplicate_of=seen.get(key))
        seen.setdefault(key,index)
        try:
            encoder.validate_os(os)
            mapping = encoder.build_ms_map(ms)
        except (ValueError, KeyError) as exc:
            results.append(dict(**row,status="invalid_encoding",reason=str(exc)))
            continue
        try:
            makespan,schedule,trace = decoder.decode(os,mapping)
        except (RuntimeError,ValueError) as exc:
            results.append(dict(**row,status="decode_failure",reason=str(exc)))
            continue
        parts = measure(decoder,operations,buffers,makespan,schedule,trace)
        results.append(dict(**row,status="valid",makespan=makespan,trace=trace,buffers=parts,
                            **{label:sum(p["areas"][i] for p in parts.values())
                               for i,label in enumerate(("s25","s33","s50"))},
                            **{label:sum(p[label] for p in parts.values()) for label in ("empty","s0","plus")}))
    return results


def save_instance(instance):
    rows = evaluate(instance,40)
    path = RAW / (instance["candidate"]+".json.gz")
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        with gzip.GzipFile(fileobj=stream, filename="", mode="wb", mtime=0, compresslevel=1) as output:
            output.write(json.dumps(dict(instance=instance,schedules=rows),separators=(",",":")).encode())
    temporary.replace(path)
    return Counter(r["status"] for r in rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=5)
    args = parser.parse_args()
    assert sha(MANIFEST) == MANIFEST.with_suffix(".sha256").read_text().strip()
    manifest = read(MANIFEST)
    assert sha(HERE/"candidate_pool.json") == manifest["pool_sha256"]
    RAW.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        status = Counter()
        for index,result in enumerate(pool.map(save_instance,manifest["samples"]),1):
            status.update(result)
            if index%12 == 0:
                print(index,dict(status),flush=True)


if __name__=="__main__":
    main()
