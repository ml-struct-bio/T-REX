"""Parent admission settings remain visible under actual role packing pressure."""
import json

import pytest

from trex import campaign_contract
from trex.llm.context_packing import pack_request
from trex.tests.fixtures.context_restructure import PRODUCTION, role_body
from trex.tests.fixtures.target_neutral_campaign import target_campaign  # noqa: F401


@pytest.mark.parametrize('role', ['planner', 'supervisor'])
@pytest.mark.parametrize('executable', [True, False])
def test_packed_roles_retain_authored_parent_floor(target_campaign, role, executable):
    target_campaign('TRIMER_SITE_LOWER', goals=[{'id': 'pH', 'description': 'pH selectivity'}])
    family = 'proton_pottsmpnn_redesign'
    criteria = {'plddt_min': 82.123, 'ipae_max_A': 9.321, 'binder_ca_rmsd_max_A': 2.456}
    def mutate(context):
        context['profile'] = 'structural_campaign'
        spec = campaign_contract.specification()
        context['success_hierarchy'] = spec['success_hierarchy']
        context['goal'] = spec['campaign_goal']
        context['capabilities'][family].update(parent_criteria=criteria.copy(), executable=executable)
    body, system = role_body(role, PRODUCTION, mutate=mutate)
    request = pack_request(body, system, max_bytes=150000, role=role)
    context = json.loads(request['validation_payload'])['task_context']
    assert context['presentation']['form'] == 'packed_core'
    assert context['methods'][family]['parent_criteria'] == criteria
    assert '82.123' in request['payload'] + request['system']


@pytest.mark.parametrize('supervisor', [True, False])
@pytest.mark.parametrize('executable', [True, False])
def test_legacy_core_also_retains_parent_floor(supervisor, executable):
    from trex.decision_context import _core_capability
    criteria = {'plddt_min': 85., 'ipae_max_A': 9., 'binder_ca_rmsd_max_A': 2.}
    view = _core_capability({'executable': executable, 'parent_criteria': criteria}, supervisor, modern=False)
    assert view['parent_criteria'] == criteria
