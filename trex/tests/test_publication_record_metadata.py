"""Current records omit retired release tags; historical bytes and links remain readable."""
from dataclasses import fields
import inspect
import json
import pytest
from trex import live_tick
from trex.archive import Archive, RECORD_FILES
from trex.archive_schema import archive_layout
from trex.identity import digest
from trex.planner import build_evidence_for_prompt
from trex.record_reconstruction import _reconstruct
from trex.schemas import EvidenceSummary, to_jsonable
from trex.tests.fixtures.planner_parsing import _empty_evidence

def new_call():
    return live_tick._llm_call_record('planner', tick_id='current', cfg_model='claude-cli/fixture', prompt_text='Existing prompt', raw_text='{}', valid=True, fail_reason=None,  abstain=True, fallback=False, latency_s=0.2, usage={'input_tokens': 3, 'output_tokens': 2})

def test_real_current_factories_and_role_view_have_no_record_schema_tag():
    evidence = _empty_evidence()
    call = new_call()
    for record in (evidence, call):
        assert not hasattr(record, 'schema_version')
        assert 'schema_version' not in to_jsonable(record)
        assert 'schema_version' not in {f.name for f in fields(type(record))}
    assert 'schema_version' not in build_evidence_for_prompt(evidence)
    assert not hasattr(evidence, 'state_label_profile')
    assert not hasattr(evidence, 'objective_standing')
    assert 'objective_standing' not in to_jsonable(evidence)
    assert 'objective_standing' not in {f.name for f in fields(EvidenceSummary)}
    assert call.tokens_in == 3 and call.tokens_out == 2 and call.abstain
