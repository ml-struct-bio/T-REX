"""Fixtures and helpers that ``test_result_processing.py`` shares with other test modules."""
from __future__ import annotations

from trex.schemas import ActionCandidate
from pathlib import Path
from trex.execution.result_processing import OutputParser, OutputParserRegistry
from trex.output_parsers import ParserContext
from trex.schemas import ActionCandidate, ResultRecord


def _candidate(method_family: str='fake_generator', *, candidate_id: str='candidate-1') -> ActionCandidate:
    return ActionCandidate(candidate_id=candidate_id, parent_result_id='parent-1', method_family=method_family, config_delta={}, hypothesis_refs=[])


def _empty_parser(output_directory: Path, parser_context: ParserContext) -> list[ResultRecord]:
    del output_directory, parser_context
    return []


def _registry(**overrides: OutputParser) -> OutputParserRegistry:
    parsers = {'af2_refilter': _empty_parser, 'proteinmpnn': _empty_parser, 'complexa': _empty_parser}
    parsers.update(overrides)
    return OutputParserRegistry(**parsers)
