"""A native lane run (the C program's JSONL) as a run folder the calibration scorer reads.

Each native row becomes the files a Python run stores for its case: detections/detections.json
(the detect stage), vetting/vetting.json (each BOI's vetting record) and bois.json, packed into
OUT/results.sqlite as runner/batch.py packs them. A row that is not COMPLETE is stored as its
state with its error and no files, so the scorer reports it MISSING.

usage: python -m calibration.native_outputs NATIVE.jsonl OUT [--log LOG.json]
"""

import argparse
import json
import tempfile
from pathlib import Path

from common import receipt, require, write
from runner.outputs import connect, pack_case, store


def case_files(row):
    """The Python run's per-case documents from one native row."""
    stages = row["stages"]
    detect, bois = stages["detect"], stages.get("bois") or {}
    source = row.get("source_id") or bois.get("source_id")
    detections = {"source_id": source, "detection_engine": "native"} | detect
    results = [boi["vetting"] for boi in bois.get("results", [])]
    vetting = {
        "source_id": source, "detection_engine": "native", "results": results,
        "policy": bois.get("policy"), "lane": bois.get("lane"),
        "decision_policy_applied": bois.get("decision_policy_applied"),
    }  # fmt: skip
    record = {k: v for k, v in bois.items() if k != "results"} | {
        "results": [{k: v for k, v in boi.items() if k != "vetting"} for boi in bois.get("results", [])]
    }  # fmt: skip
    return {
        "detections/detections.json": detections,
        "vetting/vetting.json": vetting,
        "bois.json": record,
    }


def convert(native, out, log=None):
    """OUT/results.sqlite from the native JSONL; returns the counts by state."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    database = connect(out)
    states = {}
    with open(native) as stream, tempfile.TemporaryDirectory(dir=out) as scratch:
        for ordinal, line in enumerate(stream):
            if not line.strip():
                continue
            row = json.loads(line)
            case_id, state = row["case_id"], row.get("state", "ERROR")
            states[state] = states.get(state, 0) + 1
            result = {"case_id": case_id, "state": state, "engine": "native"}
            if row.get("error"):
                result["error"] = row["error"]
            database.execute(
                "INSERT INTO jobs VALUES(?,?,?,?)",
                (case_id, ordinal, state, json.dumps(result)),
            )
            if state != "COMPLETE":
                continue
            folder = Path(scratch) / case_id
            for path, document in case_files(row).items():
                (folder / path).parent.mkdir(parents=True, exist_ok=True)
                (folder / path).write_text(json.dumps(document))
            store(database, case_id, pack_case(folder), folder)
    database.commit()
    require(sum(states.values()) > 0, f"{native} holds no rows")
    write(out / "run.json", {
        "engine": "native", "native_output": receipt(Path(native)),
        "native_log": receipt(Path(log)) if log else None, "states": states,
    })  # fmt: skip
    return states


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("native", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--log", type=Path)
    args = parser.parse_args()
    print(json.dumps(convert(args.native, args.out, args.log)))


if __name__ == "__main__":
    main()
