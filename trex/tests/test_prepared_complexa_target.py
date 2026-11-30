"""Production preparation must not promote a native-target warning to approval."""
import pytest
import yaml

from trex.campaign.preflight import PreflightReport
from trex.campaign_entry import _require_prepared_complexa_target
from trex.tests.fixtures.native_target_preflight import native_fixture
from trex.validation import Check, _complexa_target_check


@pytest.mark.parametrize("family", ["complexa_beam", "complexa_best_of_n",
                                   "complexa_fk_steering", "complexa_mcts"])
def test_eval_registration_does_not_qualify_generation(tmp_path, family):
    config, pdb, table, entry = native_fixture(tmp_path)
    # A correct registry exists, but only in the evaluation checkout.
    table.write_text(yaml.safe_dump({"target_dict_cfg": {"fixture": entry}}))
    assert _complexa_target_check(tmp_path, config, pdb, "fixture", required=True).passed
    generation = tmp_path / "different-generation-checkout"
    warning = _complexa_target_check(generation, config, pdb, "fixture", required=False)
    assert warning.status == "warn"
    with pytest.raises(ValueError, match="TREX_COMPLEXA_REPO"):
        _require_prepared_complexa_target(PreflightReport((warning,)), [family, "structure_refilter"])


def test_registered_generation_passes_without_cuda_or_model(tmp_path):
    config, pdb, table, entry = native_fixture(tmp_path)
    table.write_text(yaml.safe_dump({"target_dict_cfg": {"fixture": entry}}))
    valid = _complexa_target_check(tmp_path, config, pdb, "fixture", required=False)
    report = PreflightReport((valid, Check("CUDA", "warn", "not available on CPU")))
    _require_prepared_complexa_target(report, ["complexa_beam"])


def test_missing_native_check_is_not_a_pass():
    with pytest.raises(ValueError, match="native target check missing"):
        _require_prepared_complexa_target(PreflightReport(()), ["complexa_mcts"])


def test_non_complexa_generators_and_af2_do_not_require_native_registry():
    _require_prepared_complexa_target(PreflightReport(()), ["rfdiffusion3", "structure_refilter"])
