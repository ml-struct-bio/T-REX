"""Versioned prose resources for existing deterministic prompt builders.

This loader does not choose context, methods, scientific policies or agent roles.
Builders keep their public APIs and compose their messages from these resources.
"""
from functools import lru_cache
from importlib.resources import files
from types import MappingProxyType
import re

from .configuration_yaml import load_yaml

RESOURCE = "data/config/prompts/campaign.yaml"


@lru_cache(maxsize=1)
def _blocks():
    root = files("trex").joinpath("data/config/prompts")
    index = load_yaml(root.joinpath("campaign.yaml").read_bytes())
    if (not isinstance(index, dict) or set(index) != {"schema", "modules"}
            or index["schema"] != "trex.campaign-prompt-index.v1"
            or not isinstance(index["modules"], list) or not index["modules"]
            or any(not isinstance(name, str) or not re.fullmatch(r"[a-z_]+\.yaml", name)
                   or name == "campaign.yaml" for name in index["modules"])
            or len(set(index["modules"])) != len(index["modules"])):
        raise ValueError("Invalid campaign prompt module index")
    blocks = {}
    for name in index["modules"]:
        module = _parse_blocks(load_yaml(root.joinpath(name).read_bytes()))
        duplicate = blocks.keys() & module.keys()
        if duplicate:
            raise ValueError(f"Duplicate prompt block ownership: {sorted(duplicate)}")
        blocks.update(module)
    return MappingProxyType(blocks)


def _parse_blocks(data):
    if (not isinstance(data, dict) or set(data) != {"schema", "blocks"}
            or data["schema"] != "trex.campaign-prompt-blocks.v1"
            or not isinstance(data["blocks"], dict)
            or any(not isinstance(k, str) or not isinstance(v, str) for k, v in data["blocks"].items())):
        raise ValueError("Invalid campaign prompt resource")
    return data["blocks"]


def text(key: str) -> str:
    return _blocks()[key]
