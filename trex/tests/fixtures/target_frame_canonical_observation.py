"""Fixtures and helpers that ``test_target_frame_canonical_observation.py`` shares with other test modules."""

import json
import numpy as np
import pytest
from trex.af2_observation import file_sha256, recompute, save_observation


def arrays():
    ref = np.array([[0, 0, 0], [2, 0, 0], [0, 3, 0], [0, 0, 4], [2, 2, 5]], dtype=float)
    pred = ref.copy()
    pred[3:, 2] += 2
    rotation = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
    pred = pred @ rotation + [10, -3, 7]
    pae = np.zeros((5, 5))
    pae[:3, 3:] = 2
    pae[3:, :3] = 6
    return dict(plddt_0_1=np.array([.1, .1, .1, .8, 1.]), pae_A=pae,
                reference_CA=ref, prediction_CA=pred, seq_mask=np.ones(5),
                reference_CA_mask=np.ones(5), target_length=np.array(3))


@pytest.fixture
def saved_observation(tmp_path):
    from trex.af2_observation import json_sha256
    from trex.af2_protocol import refilter_protocol, protocol_hash
    a = arrays()
    # The actual ColabDesign aux is already aligned into the input target frame.
    a["prediction_CA"] = a["reference_CA"].copy()
    a["prediction_CA"][3:, 2] += 2
    def write(path, coordinates):
        names = ["ALA", "GLY", "CYS", "TRP", "TYR"]
        lines = []
        for i, (xyz, name) in enumerate(zip(coordinates, names)):
            chain, pos = ("A", i+1) if i < 3 else ("B", i-2)
            lines.append(f"ATOM  {i+1:5d}  CA  {name:3s} {chain}{pos:4d}    "
                         f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00 90.00           C")
        path.write_text("\n".join(lines) + "\nEND\n")
    source, pred = tmp_path / "input.pdb", tmp_path / "prediction.pdb"
    write(source, a["reference_CA"])
    write(pred, a["prediction_CA"])
    ref37 = np.zeros((5, 37, 3)); ref37[:, 1] = a["reference_CA"]
    pred37 = np.zeros((5, 37, 3)); pred37[:, 1] = a["prediction_CA"]
    mask = np.zeros((5, 37)); mask[:, 1] = 1
    raw = recompute(a)
    audit = save_observation(aux=dict(plddt=a["plddt_0_1"], pae=a["pae_A"], atom_positions=pred37, i_ptm=.81),
        inputs=dict(seq_mask=a["seq_mask"], batch=dict(all_atom_positions=ref37, all_atom_mask=mask)),
        target_length=3, input_pdb=source, reference_pdb=source, target_chains="A", binder_chain="B",
        out_dir=tmp_path, native_metrics=raw, prediction_frame="native_target_aligned")
    protocol = refilter_protocol("af2_refold", model_names=["model_1_multimer_v3"],
                                  num_recycles=3, use_initial_guess=True)
    identity = dict(input_sha256=file_sha256(source), seed=0, target_chain="A", binder_chain="B",
                    observation_profile="canonical_af2_target_aligned", metric_reference_sha256=file_sha256(source))
    provenance = dict(weights={"fixture": "synthetic"}, runner_files={"fixture": "synthetic"})
    report = dict(input_pdb=str(source), target_chain="A", binder_chain="B", metric_audit=audit,
        observation_profile="canonical_af2_target_aligned", native_metrics=dict(raw), metrics=dict(raw, iptm=.81, predicted_pdb=str(pred),
            model_names=["model_1_multimer_v3"]), execution_input=identity,
        scoring_protocol=protocol, scoring_protocol_sha256=protocol_hash(protocol),
        prediction_sha256=file_sha256(pred), evaluator_provenance=provenance,
        evaluator_provenance_sha256=json_sha256(provenance))
    (tmp_path / "af2_expected_protocol.json").write_text(json.dumps(protocol))
    (tmp_path / "af2_expected_input.json").write_text(json.dumps(identity))
    return report


def parse_saved(path, report):
    from trex.output_parsers.af2_refilter import parse_af2_refilter_output
    from trex.output_parsers.types import ParserContext
    (path / "af2_refilter_result.json").write_text(json.dumps(report))
    return parse_af2_refilter_output(path, ParserContext(target_id="fixture", runtime_bucket_id="fixture",
        candidate_id="fixture", parent_ids=[], binder_chain="B", target_chains_csv="A"))[0]
