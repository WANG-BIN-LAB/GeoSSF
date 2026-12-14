"""CATH 4.2 report membership shared by both GeoSSF entry points."""

import json
import warnings
from pathlib import Path


def partition_indices(ids, chain_set=None):
    """Map domain IDs to cache indices, preserving cache order for each subset."""
    ids = list(ids)
    if chain_set is not None:
        warnings.warn(
            "--chain-set selects the legacy length and chain-count filters. "
            "Omit it for the manuscript Short and Single subsets.",
            UserWarning, stacklevel=2,
        )
        meta = {}
        with open(chain_set, encoding="utf-8") as stream:
            for line in stream:
                item = json.loads(line)
                meta[item["name"]] = (len(item["seq"]), item["num_chains"])
        return {
            "all": list(range(len(ids))),
            "short": [i for i, name in enumerate(ids) if meta[name][0] <= 100],
            "single": [i for i, name in enumerate(ids) if meta[name][1] == 1],
        }

    folder = Path(__file__).resolve().parent
    expected = json.loads((folder / "spilit.json").read_text(encoding="utf-8"))["test"]
    subsets = json.loads((folder / "cath_test_subsets.json").read_text(encoding="utf-8"))
    available = set(ids)
    if len(ids) != 1120 or len(available) != 1120 or available != set(expected):
        raise ValueError(
            "The CATH test cache must match all 1,120 unique IDs in dataset/spilit.json "
            f"(missing {len(set(expected) - available)}, unexpected {len(available - set(expected))}, "
            f"duplicates {len(ids) - len(available)})."
        )

    result = {"all": list(range(len(ids)))}
    for group, size in (("short", 94), ("single", 103)):
        members = set(subsets[group])
        if len(subsets[group]) != size or len(members) != size or not members <= available:
            raise ValueError(f"Expected {size} unique CATH test IDs in {group}.")
        result[group] = [i for i, name in enumerate(ids) if name in members]
    return result
