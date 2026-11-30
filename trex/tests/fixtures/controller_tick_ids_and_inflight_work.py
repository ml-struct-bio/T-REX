"""Fixtures and helpers that ``test_controller_tick_ids_and_inflight_work.py`` shares with other test modules."""

from trex.tests.fixtures.tranche_controller import bridge


def _authored_msa_definition(bridge, tmp_path, rows):
    from trex.tests.fixtures.target_msa_binding import definition
    authored = definition(bridge, tmp_path)  # target chain A, sequence AGC
    alignment = tmp_path / f"authored_{len(rows)}_rows.a3m"
    alignment.write_text("".join(f">row{i}\n{row}\n" for i, row in enumerate(rows)))
    authored.campaign.target.msa["A"]["unpaired"] = alignment
    return authored


def _px_registry(tmp_path):
    from trex.campaign import target_assets as assets
    from trex.tests.fixtures.target_msa_binding import px_runtime
    return {"methods": {"pxdesign": {}}, "methods_runtime": assets._ref(px_runtime(tmp_path))}
