"""Current parent rules and frozen resource scope reach the decision view truthfully."""
import copy
import pytest

from trex.execution import campaign_runtime as runtime
from trex.tests.fixtures.campaign_control import campaign
from trex.tests.fixtures.tranche_controller import bridge




@pytest.mark.parametrize('limits,status,separate', [
    (None, 'unknown', None),
    ({'scope': 'campaign', 'gpu_h': 10., 'cpu_core_h': 100., 'total_cpu_core_h': 100., 'max_gpu_fraction': 1.},
     'shared_campaign', False),
    ({'gpu_h': 1., 'cpu_core_h': 8., 'total_cpu_core_h': 16., 'max_gpu_fraction': .1},
     'historical_pilot', True),
])
def test_budget_view_uses_recorded_scope_without_mutation(limits, status, separate):
    state = {'total_gpu_h': 10., 'ph_limits': limits}
    before = copy.deepcopy(state)
    view = runtime._pilot_budget(None, state, {'supply': None})
    assert view['status'] == status and view['separate_ph_cap'] is separate
    if separate:
        assert view['ph_limits'] == limits
    assert view['mandatory_matched_block'] is False
    assert state == before


def test_historical_budget_view_agrees_with_retained_ledger_ceiling(tmp_path):
    from trex.tests.fixtures.proton_admission import ph_ledger, paired_launch
    ledger = ph_ledger(tmp_path)
    before = ledger.read()
    view = runtime._pilot_budget(None, before, {})
    assert view['status'] == 'historical_pilot' and view['ph_limits']['gpu_h'] == 1.
    with pytest.raises(ValueError, match='pH commitment'):
        paired_launch(ledger, native_cap_gpu_h=.9)
    assert ledger.read() == before
