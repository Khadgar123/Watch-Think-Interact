import os
import re
from pathlib import Path


_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_LEGACY_DATA_ROOT = Path(
    os.environ.get("THINKSTREAM_LEGACY_DATA_ROOT", _PROJECT_ROOT / "data" / "legacy")
).expanduser()

STREAM_COLD_START = {
    "annotation_path": str(_LEGACY_DATA_ROOT / "streaming_cot_cold_processed_5_20.jsonl"),
    "data_path": "./",
}

STREAM_RLVR = {
    "annotation_path": str(_LEGACY_DATA_ROOT / "streaming_rlvr_processed.jsonl"),
    "data_path": "./",
}

STREAM_AGENT_RL = {
    "annotation_path": str(_LEGACY_DATA_ROOT / "agent" / "rl_pool.jsonl"),
    "data_path": "./",
}

data_dict = {
    "stream_cold_start": STREAM_COLD_START,
    "stream_rlvr": STREAM_RLVR,
    "stream_agent_rl": STREAM_AGENT_RL,
}


def parse_sampling_rate(dataset_name):
    match = re.search(r"%(\d+)$", dataset_name)
    if match:
        return int(match.group(1)) / 100.0
    return 1.0


def data_list(dataset_names):
    config_list = []
    for dataset_name in dataset_names:
        sampling_rate = parse_sampling_rate(dataset_name)
        dataset_name = re.sub(r"%(\d+)$", "", dataset_name)
        if dataset_name in data_dict.keys():
            config = data_dict[dataset_name].copy()
            config["sampling_rate"] = sampling_rate
            config_list.append(config)
        else:
            raise ValueError(f"do not find {dataset_name}")
    return config_list
