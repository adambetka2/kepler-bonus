"""The survey's light curves from the local KBonus shards, prepared as the survey prepared them."""

import json
from functools import lru_cache

import numpy as np
import pyarrow.parquet as pq

from calibration.sample_builder import LC2_COLUMNS, config
from calibration.sap_sample import VIEW, view_columns
from common import require
from photometry import program
from photometry.star_share import lc2_quarters

INDEX = "/Volumes/discPCIe/data/index.sqlite"


@lru_cache(maxsize=12)
def shard_file(path):
    """An open shard table and each source's row groups."""
    table = pq.ParquetFile(path)
    at = table.schema_arrow.get_field_index("source_id")
    groups = {}
    for g in range(table.num_row_groups):
        first = table.metadata.row_group(g).column(at).statistics.min
        groups.setdefault(int(first), []).append(g)
    return table, groups


def source_table(path, source_id, columns=None):
    table, groups = shard_file(str(path))
    return table.read_row_groups(groups[int(source_id)], columns=columns)


def shard_of(source_id):
    return program.locate_source(source_id, INDEX)


def prepared_packet(shard, case, stellar, usable, out):
    """A light curve's packet for the C program in `out`; its usable cadences must be the survey's."""
    program.source_table = source_table  # the same rows, each shard opened once
    lane, source_id = case.split(":")
    columns = (
        view_columns(VIEW)
        if lane == VIEW
        else {k: v for k, v in LC2_COLUMNS.items() if k != "raw"}
    )
    table = source_table(shard / "cadence.parquet", source_id, list(columns.values()))
    arrays = {k: table[name].to_numpy() for k, name in columns.items()}
    if lane == VIEW:
        arrays["star_share"], _ = program.star_shares(
            arrays["quarter"], *lc2_quarters(shard, source_id)
        )
    prepared, scales = program.prepare_arrays(arrays, config()["photometry"], lane)
    require(int(prepared["mask"].sum()) == usable, f"{case}: not the survey's cadences")
    folder = out / case.replace(":", "-")
    folder.mkdir()
    np.savez(folder / "photometry.npz", **prepared)
    packet = {"source_id": source_id, "view": lane, "exposure_days": 0.02043361111111111, "stellar": stellar,
              "normalization_by_quarter": scales}  # fmt: skip
    (folder / "packet.json").write_text(json.dumps(packet))
    return folder
