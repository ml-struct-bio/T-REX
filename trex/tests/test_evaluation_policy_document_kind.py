"""Clear evaluation document kinds retain exact numerical policy bindings."""
from copy import deepcopy
import hashlib,json
from importlib.resources import files
import pytest
from trex.configuration_yaml import load_yaml
from trex.evaluation_policy import StructuralBaseline,baseline,resolve,from_document

@pytest.mark.parametrize("override",[None,{"pLDDT":93.}])
def test_current_kind_and_hash_roundtrip(override):
    policy=resolve("canonical_af2_binder_aligned",override);doc=policy.document()
    assert doc["schema"]=="trex.resolved-evaluation-policy"
    body={k:v for k,v in doc.items() if k!="sha256"}
    assert hashlib.sha256(json.dumps(body,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()==doc["sha256"]
    assert from_document(doc)==policy
    assert doc["axes"]["pLDDT"]["threshold"]==(93. if override else 90.)
    assert doc["axes"]["iPAE"]["threshold"]==7/31
    assert doc["axes"]["binder_scRMSD"]["threshold"]==1.5
    assert doc["near_miss_max_hard_fail_margin_multiplier"]==1.

def test_packaged_kind_matches_reader_without_old_alias():
    data=load_yaml(files("trex").joinpath("data/config/evaluation/structural_baseline.yaml").read_bytes())
    assert data["schema"]=="trex.structural-baseline"
    assert StructuralBaseline.parse(data)==baseline()
    old=deepcopy(data);old["schema"]+=".v1"
    with pytest.raises(ValueError):StructuralBaseline.parse(old)

def test_old_kind_rejected_even_with_recomputed_hash():
    doc=resolve("canonical_af2_binder_aligned").document();doc["schema"]+=".v1"
    body={k:v for k,v in doc.items() if k!="sha256"}
    doc["sha256"]=hashlib.sha256(json.dumps(body,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
    with pytest.raises(ValueError):from_document(doc)
