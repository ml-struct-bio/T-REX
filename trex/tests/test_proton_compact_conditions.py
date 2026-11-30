import json
import shutil

import pytest

from trex.proton.contracts import (execution_arms, request_arms, select_execution,
                                  validate_endpoint, arm_key)


def test_maximum_request_has_bounded_identity_and_unchanged_endpoint_keys():
    authority = select_execution({'request':{}, 'comparison_group_id':'g', 'design_keys':['obsolete']},
                                 {'max_outputs':2**31})
    assert len(json.dumps(authority)) < 300
    assert 'design_keys' not in authority
    arms = request_arms(authority['request'])
    assert len(arms) == 2**31 and arms[-1]['solver_seed'] == 2**31-1
    first_arm = {'lambda':.3, 'solver_seed':0}
    assert arm_key('g', arms[0]) == arm_key('g', first_arm)


@pytest.mark.parametrize('values', [{'max_outputs':True}, {'solver_seed':True}, {'combined_lambda':float('nan')},
    {'combined_lambda':True}, {'max_outputs':2**31, 'solver_seed':1}])
def test_invalid_conditions_fail_without_expansion(values):
    with pytest.raises(ValueError):
        execution_arms(values)


def test_request_rejects_missing_current_conditions():
    with pytest.raises(ValueError, match='compact conditions'):
        request_arms({'mode':'campaign_design', 'arms':[], 'conditions':{}})


def compact_outputs(tmp_path):
    from trex.tests.fixtures.proton_multichain import trimer_outputs
    root = trimer_outputs(tmp_path)
    # The fixture helper may return (root, group); keep the root.
    root = root[0] if isinstance(root, tuple) else root
    request = json.loads((root/'request.json').read_text())
    request.update(mode='campaign_design', conditions=execution_arms({'max_outputs':2**31}).descriptor)
    (root/'request.json').write_text(json.dumps(request))
    for path in (root/'H').glob('*/receipt.json'):
        receipt = json.loads(path.read_text())
        if receipt['lambda'] != .3:
            shutil.rmtree(path.parent)
        else:
            receipt['final_emission_ordinal'] = receipt['solver_seed']
            path.write_text(json.dumps(receipt))
    return root


def test_partial_large_request_reads_only_actual_outputs(tmp_path):
    from trex.proton.outputs import read_outputs
    data = read_outputs(compact_outputs(tmp_path))
    assert len(data['endpoints']) == 2
    group, = data['groups']
    assert group['required_count'] == 2**31 and group['missing_count'] == 2**31-2
    assert not group['paired_native_terminal']


@pytest.mark.parametrize('changes', [{'lambda':.4}, {'solver_seed':-1}, {'final_emission_ordinal':True},
    {'final_emission_ordinal':100}, {'comparison_group_id':'foreign'}, {'design_key':'wrong'}])
def test_compact_output_rejects_wrong_identity(tmp_path, changes):
    from trex.proton.outputs import read_outputs
    root = compact_outputs(tmp_path)
    path = next((root/'H').glob('*/receipt.json'))
    receipt = json.loads(path.read_text())
    receipt.update(changes)
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError):
        read_outputs(root)
