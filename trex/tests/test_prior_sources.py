"""Optional source links preserve recorded identities and reviewed claim facts."""
from copy import deepcopy
import hashlib
import json

import pytest

from trex.campaign_objective import PROFILE
from trex.identity import digest
from trex.prior_sources import normalize_prior_sources
from trex.target_context import direct_prior_view, load_context, prompt_view


EMPTY = [None, "", " \t\n", [], [None], ["", None, " \t"]]


def _claim(**extra):
    return {"id": "reviewed_fact", "scope": "hypothesis", "text": "An operator-authored hypothesis.", **extra}


def _source(title="Reviewed paper"):
    return {"title": title, "url": "https://example.org/paper", "doi": "10.fixture/paper",
            "reviewed_at": "2026-11-07", "retrieval_note": "Recorded local review.",
            "future_metadata": {"values": [None, False, 1, 1.0]}}


def _context():
    sequence = "ACDEFGHI"
    return {"schema": 'trex.target-context',
            "target": {"sequence": sequence, "sequence_sha256": hashlib.sha256(sequence.encode()).hexdigest(),
                       "residue_start": 1},
            "objectives": {"allocation": {"profile": PROFILE}, "secondary_goals": []},
            "claims": [_claim()]}


@pytest.mark.parametrize("refs", EMPTY)
def test_empty_reference_variants_omit_only_the_reference_field(refs):
    original = {"sources": {"paper": _source()}, "claims": [_claim(source_ids=refs)]}
    before = deepcopy(original)
    shown = normalize_prior_sources(original)
    assert shown["claims"] == [_claim()]
    assert shown["sources"] == original["sources"]
    assert original == before
    assert normalize_prior_sources(shown) == shown


def test_absent_source_fields_do_not_hide_claims_or_create_placeholders():
    original = {"claims": [_claim()], "future_metadata": {"keep": [False, None]}}
    assert normalize_prior_sources(original) == original
    shown = normalize_prior_sources(original)
    shown["future_metadata"]["keep"].append("changed")
    assert original["future_metadata"]["keep"] == [False, None]


@pytest.mark.parametrize("catalog", [*EMPTY, {}])
def test_empty_catalog_variants_are_omitted_without_invented_links(catalog):
    original = {"sources": catalog, "claims": [_claim(source_ids=[None, " "])]}
    assert normalize_prior_sources(original) == {"claims": [_claim()]}


def test_scalar_reference_is_one_exact_id_not_an_iterable_of_characters():
    original = {"sources": {"paper": _source()}, "claims": [_claim(source_ids="paper")]}
    shown = normalize_prior_sources(original)
    assert shown["claims"][0]["source_ids"] == ["paper"]
    assert original["claims"][0]["source_ids"] == "paper"
    assert shown["sources"] == original["sources"]


def test_references_deduplicate_in_first_seen_order_and_ignore_blank_entries():
    original = {"sources": {"paper": _source(), "other": _source("Other")},
                "claims": [_claim(source_ids=[None, "other", "paper", "", "other", " paper ", "\t"])]}
    shown = normalize_prior_sources(original)
    assert shown["claims"][0]["source_ids"] == ["other", "paper"]
    assert normalize_prior_sources(shown) == shown


def test_exact_original_catalog_key_takes_precedence_over_trimmed_alias():
    original = {"sources": {"paper": _source("Plain"), " paper ": _source("Spaced")},
                "claims": [_claim(source_ids=[" paper ", "paper", "\tpaper\t"])]}
    shown = normalize_prior_sources(original)
    assert shown["claims"][0]["source_ids"] == [" paper ", "paper"]
    assert shown["sources"][" paper "]["title"] == "Spaced"
    assert list(shown["sources"]) == ["paper", " paper "]


@pytest.mark.parametrize("refs", [True, False, 0, 1, 1.0, {}, {"paper": True}, [[]], [["paper"]], [False]])
def test_invalid_nonempty_reference_shapes_raise_clear_valueerror(refs):
    with pytest.raises(ValueError, match="source_ids"):
        normalize_prior_sources({"sources": {"paper": _source()}, "claims": [_claim(source_ids=refs)]})


@pytest.mark.parametrize("refs", ["missing", ["missing"], [" paperX "]])
def test_unknown_meaningful_reference_is_never_silently_dropped(refs):
    with pytest.raises(ValueError, match="unknown prior source"):
        normalize_prior_sources({"sources": {"paper": _source()}, "claims": [_claim(source_ids=refs)]})


def test_meaningful_reference_without_catalog_is_not_treated_as_unsourced_claim():
    with pytest.raises(ValueError, match="unknown prior source"):
        normalize_prior_sources({"claims": [_claim(source_ids="paper")]})


@pytest.mark.parametrize("catalog", [False, 0, "paper", ["paper"], [{}], {"paper": []}, {1: {}}])
def test_nonempty_catalog_requires_the_existing_named_metadata_shape(catalog):
    with pytest.raises(ValueError, match="sources"):
        normalize_prior_sources({"sources": catalog, "claims": [_claim()]})


def test_metadata_claim_scope_text_and_outer_hash_are_preserved_privately():
    original = {"sha256": "f" * 64, "sources": {"paper": _source()},
                "claims": [_claim(source_ids="paper", future_claim_metadata={"retain": [False, None]})],
                "future_outer_metadata": {"retain": [1, 1.0]}}
    before = deepcopy(original)
    original_hash = digest(original)
    shown = normalize_prior_sources(original)
    assert shown["sha256"] == original["sha256"]
    assert shown["claims"][0]["scope"] == original["claims"][0]["scope"]
    assert shown["claims"][0]["text"] == original["claims"][0]["text"]
    assert shown["sources"] == original["sources"]
    shown["sources"]["paper"]["future_metadata"]["values"].append("changed")
    shown["claims"][0]["future_claim_metadata"]["retain"].append("changed")
    shown["future_outer_metadata"]["retain"].append("changed")
    assert original == before and digest(original) == original_hash


@pytest.mark.parametrize("prior", [None, "Historical prose", {"in_system_prompt": "STATIC CONTEXT", "sha256": "f" * 64}])
def test_old_prose_and_static_stubs_remain_unchanged(prior):
    assert normalize_prior_sources(prior) == prior


def test_direct_view_keeps_linked_metadata_and_omits_only_unlinked_catalog_entries():
    prior = {"sha256": "a" * 64, "sources": {"paper": _source(), "unused": _source("Unused")},
             "claims": [_claim(source_ids="paper"), _claim(id="unsourced")], "objectives": {"legacy": "private"}}
    before = deepcopy(prior)
    shown = direct_prior_view(prior)
    assert shown["sources"] == {"paper": prior["sources"]["paper"]}
    assert shown["claims"][0]["source_ids"] == ["paper"]
    assert shown["claims"][1] == prior["claims"][1]
    assert prior == before
    assert "sources" not in direct_prior_view({"sources": prior["sources"], "claims": [_claim()]})


@pytest.mark.parametrize("empty", EMPTY)
def test_loader_accepts_unsourced_claims_and_returns_original_file_data_and_hash(tmp_path, empty):
    data = _context()
    data["sources"] = empty
    data["claims"][0]["source_ids"] = empty
    path = tmp_path / "context.json"
    path.write_text(json.dumps(data))
    original = path.read_bytes()
    expected = hashlib.sha256(original).hexdigest()
    restored, source_hash = load_context(path, expected_sha256=expected)
    assert restored == data and source_hash == expected
    shown = prompt_view(restored, source_hash)
    assert "sources" not in shown and shown["claims"] == [_claim()]
    assert restored == data and path.read_bytes() == original


@pytest.mark.parametrize("with_claims", [False, True])
def test_loader_missing_optional_source_fields_and_claims_stays_valid(tmp_path, with_claims):
    data = _context()
    if not with_claims:
        data.pop("claims")
    path = tmp_path / "context.json"
    path.write_text(json.dumps(data))
    restored, source_hash = load_context(path)
    assert restored == data
    shown = prompt_view(restored, source_hash)
    assert "sources" not in shown and shown["claims"] == ([_claim()] if with_claims else [])


def test_loader_scalar_reference_and_whitespace_alias_preserve_frozen_raw_input(tmp_path):
    data = _context()
    data["sources"] = {"paper": _source()}
    data["claims"][0]["source_ids"] = " paper "
    path = tmp_path / "context.json"
    path.write_text(json.dumps(data))
    before = path.read_bytes()
    restored, source_hash = load_context(path)
    assert restored["claims"][0]["source_ids"] == " paper "
    shown = prompt_view(restored, source_hash)
    assert shown["claims"][0]["source_ids"] == ["paper"]
    assert shown["sources"] == data["sources"]
    assert path.read_bytes() == before


@pytest.mark.parametrize("defect", ["unknown_ref", "http_source", "invalid_scope"])
def test_optional_sources_do_not_relax_meaningful_link_https_or_scope_validation(tmp_path, defect):
    data = _context()
    if defect == "unknown_ref":
        data["claims"][0]["source_ids"] = "missing"
    elif defect == "http_source":
        data["sources"] = {"paper": {"url": "http://example.org/paper"}}
    else:
        data["claims"][0]["scope"] = "unsupported_scope"
    path = tmp_path / "context.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        load_context(path)


def test_source_normalization_keeps_all_background_facts_without_goal_filter(monkeypatch):
    from trex import campaign_profiles, campaign_contract
    monkeypatch.setattr(campaign_profiles, "modern_reasoning", lambda *args: True)
    data = _context()
    data["sources"] = {"paper": _source()}
    data["objectives"]["secondary_goals"] = [{"id": "selected", "description": "Authored endpoint"}]
    data["claims"] = [_claim(source_ids="paper"),
                      _claim(id="selected_claim", source_ids=[None, "paper", "paper"], goal_ids=["selected"]),
                      _claim(id="omitted_claim", source_ids=[], goal_ids=["other"])]
    original = deepcopy(data)
    normalized = normalize_prior_sources(data)
    assert [claim["id"] for claim in normalized["claims"]] == ["reviewed_fact", "selected_claim", "omitted_claim"]
    shown = prompt_view(data, digest(data))
    assert [claim["id"] for claim in shown["claims"]] == ["reviewed_fact", "selected_claim"]
    assert 'goal_claim_coverage' not in shown
    assert [claim.get('source_ids') for claim in shown['claims']] == [['paper'], ['paper']]
    assert shown['claims'][1]['goal_ids'] == ['selected']
    assert all(claim["scope"] == "hypothesis" and claim["text"] == _claim()["text"] for claim in shown["claims"])
    assert data == original
