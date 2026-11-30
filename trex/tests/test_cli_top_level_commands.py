"""CLI command layout: the prepared-run lifecycle is top level
(``trex prepare/approve/verify-run/drain/drain-status/readout``); tau, ph-p1-receipt,
method-receipt and profile are ``trex campaign`` subcommands; an unknown top-level command is rejected.

Each command parses to its handler with the arguments of its parser builder.
"""

from __future__ import annotations

import argparse
import re

import pytest

from trex import cli
from trex import campaign_entry as ce
from trex.proton import ph_p1_qualification, tau_operator


UNKNOWN_COMMAND = "not-a-command"
TOP_LEVEL = {
    "prepare": ("prepare", ["--config", "c.yaml", "--receipts", "r.json", "--installation-profile", "i.env",
                            "--run-id", "run-id", "--run-root", "/tmp/run-id", "--dry-run"]),
    "approve": ("approve", ["--run", "/tmp/run", "--reviewer", "someone"]),
    "verify-run": ("verify_run", ["--run", "/tmp/run", "--stage", "launch"]),
    "drain": ("drain", ["--run", "/tmp/run", "--worker-gpus", "0,1", "--max-wall-h", "2"]),
    "drain-status": ("drain_status", ["--run", "/tmp/run"]),
    "readout": ("readout", ["--run", "/tmp/run"]),
}

CAMPAIGN = {
    "tau-status": (tau_operator, "_status_command", ["--archive", "/tmp/a", "--export-gate"]),
    "tau-freeze": (tau_operator, "_freeze_command",
                   ["--archive", "/tmp/a", "--tau", "{}", "--reviewer", "r", "--rationale", "why"]),
    "tau-unblind-forfeit": (tau_operator, "_forfeit_command",
                            ["--archive", "/tmp/a", "--reason", "why", "--operator", "op"]),
    "ph-p1-receipt": (ph_p1_qualification, "_command",
                      ["--panel", "p.json", "--tranche-config", "t.json", "--status",
                       ph_p1_qualification.STATUSES[0], "--reviewer", "r", "--rationale", "why",
                       "--limitation", "l", "--out", "o.json"]),
    "method-receipt": (ce, "method_receipt",
                       ["--config", "c.yaml", "--family", "f", "--evaluator-report", "e.json", "--status",
                        "qualified", "--native-parameters", "n.json", "--output-bound", "o.json",
                        "--reviewer", "r", "--rationale", "why", "--out", "out.json"]),
    "profile": (ce, "profile", ["--config", "c.yaml"]),
}

ORIGINAL_CAMPAIGN = ("show", "preflight", "status")


def _subparsers(parser: argparse.ArgumentParser) -> dict:
    (action,) = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
    return action.choices


def _signature(parser: argparse.ArgumentParser) -> list:
    return [(tuple(a.option_strings), a.dest, a.required, repr(a.default), repr(a.choices), repr(a.nargs),
             type(a).__name__, getattr(a.type, "__name__", repr(a.type)), a.help)
            for a in parser._actions]


def _reference(builder) -> dict:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="cmd")
    builder(commands)
    return _subparsers(parser)


@pytest.mark.parametrize("name", sorted(TOP_LEVEL))
def test_top_level_command_parses_to_the_previous_handler(name):
    handler, argv = TOP_LEVEL[name]
    args = cli._parser().parse_args([name, *argv])
    assert args.command == name
    assert args.command_handler is getattr(ce, handler)


@pytest.mark.parametrize("name", sorted(CAMPAIGN))
def test_campaign_subcommand_parses_to_the_previous_handler(name):
    module, handler, argv = CAMPAIGN[name]
    args = cli._parser().parse_args(["campaign", name, *argv])
    assert args.command == "campaign" and args.campaign_command == name
    assert args.command_handler is getattr(module, handler)


@pytest.mark.parametrize("name", sorted(TOP_LEVEL))
def test_main_dispatches_top_level_commands(name, monkeypatch):
    handler, argv = TOP_LEVEL[name]
    seen = []
    monkeypatch.setattr(ce, handler, lambda args: seen.append(args) or 17)
    assert cli.main([name, *argv]) == 17
    assert len(seen) == 1 and seen[0].command == name


@pytest.mark.parametrize("name", sorted(CAMPAIGN))
def test_main_dispatches_campaign_subcommands(name, monkeypatch):
    module, handler, argv = CAMPAIGN[name]
    seen = []
    monkeypatch.setattr(module, handler, lambda args: seen.append(args) or 19)
    assert cli.main(["campaign", name, *argv]) == 19
    assert len(seen) == 1 and seen[0].campaign_command == name


def test_arguments_are_those_of_the_unchanged_parser_builders():
    top = _subparsers(cli._parser())
    campaign = _subparsers(top["campaign"])
    reference = {**_reference(ce.add_parsers), **_reference(ce.add_receipt_parsers),
                 **_reference(tau_operator.add_parsers),
                 **_reference(ph_p1_qualification.add_parser)}
    assert sorted(reference) == sorted([*TOP_LEVEL, *CAMPAIGN])
    for name in TOP_LEVEL:
        assert _signature(top[name]) == _signature(reference[name]), name
    for name in CAMPAIGN:
        assert _signature(campaign[name]) == _signature(reference[name]), name


def test_command_names_and_no_collisions():
    top = _subparsers(cli._parser())
    for name in TOP_LEVEL:
        assert name in top
    # No campaign subcommand shares a name with a top-level command (the public best-N `trex export` included).
    assert not set(CAMPAIGN) & set(top)
    assert not set(TOP_LEVEL) & set(_subparsers(top["campaign"]))
    campaign = _subparsers(top["campaign"])
    assert sorted(campaign) == sorted([*ORIGINAL_CAMPAIGN, *CAMPAIGN])
    from trex.campaign import cli as campaign_cli
    handlers = {"show": campaign_cli._show, "preflight": campaign_cli._preflight, "status": campaign_cli._status}
    for name, handler in handlers.items():
        assert campaign[name].get_default("command_handler") is handler, name
    # The top-level public commands keep their handlers.
    from trex import public_cli
    assert top["design"].get_default("command_handler") is public_cli._design
    assert top["export"].get_default("command_handler") is public_cli._export
    assert top["status"].get_default("command_handler") is campaign_cli._status


@pytest.mark.parametrize("argv", [[UNKNOWN_COMMAND, "prepare", "--config", "c.yaml"],
                                  [UNKNOWN_COMMAND, "export", "--archive", "a"],
                                  [UNKNOWN_COMMAND, "--help"]])
def test_unknown_top_level_command_is_rejected(argv, capsys):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(argv)
    assert exit_info.value.code == 2
    assert f"invalid choice: '{UNKNOWN_COMMAND}'" in capsys.readouterr().err


def test_help_lists_the_new_commands(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    text = capsys.readouterr().out
    for name in TOP_LEVEL:
        assert re.search(rf"\b{re.escape(name)}\b", text), name
    with pytest.raises(SystemExit):
        cli.main(["campaign", "--help"])
    text = capsys.readouterr().out
    for name in CAMPAIGN:
        assert name in text, name


def _launch():
    return ce.Launch(("0", "1", "2", "3"), 12., 48., 10, 0, 4, 16, "fixture", "gpu", "a100")


@pytest.mark.parametrize("allocation_cutoff", [False, True])
def test_generated_scripts_use_the_new_commands(tmp_path, allocation_cutoff):
    run = tmp_path / "run"
    run.mkdir()
    ce.write_launch_scripts(run, _launch(), python="/fixture/python", foldseek="/fixture/foldseek",
                            dry_run=True, allocation_cutoff=allocation_cutoff)
    launch = (run / ce.FILES["launch"]).read_text()
    drain = (run / ce.FILES["post_drain"]).read_text()
    assert '"$PY" -m trex.cli verify-run --run "$RUN" --stage launch' in launch
    assert "(written by `trex prepare`; never submitted by it)" in launch
    # Results are exported with `trex export`; prepare writes no export script.
    assert not (run / "post_export.sh").exists()
    if allocation_cutoff:
        assert "use CPU readout" in drain
    else:
        assert '"$PY" -m trex.cli verify-run --run "$RUN" --stage drain' in drain
        assert 'exec "$PY" -m trex.cli drain --run "$RUN" --worker-gpus 0,1,2,3' in drain


def test_run_verification_invokes_top_level_verify_run(tmp_path, monkeypatch):
    run = tmp_path / "run"
    (run / "source").mkdir(parents=True)
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return argparse.Namespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(ce.subprocess, "run", fake_run)
    value = ce.run_verification(run, stage="launch", python="/fixture/python")
    assert value["status"] == "passed"
    (command,) = calls
    assert command[command.index("/fixture/python"):] == [
        "/fixture/python", "-m", "trex.cli", "verify-run", "--run", str(run), "--stage", "launch"]


def test_operator_hints_name_the_new_commands(tmp_path):
    from trex.campaign.execution_policy import require_simple_controller
    from trex.campaign.preflight import _tranche_config_check
    with pytest.raises(ValueError, match=r"`trex prepare`"):
        require_simple_controller("legacy", "x.json")
    with pytest.raises(ValueError, match=r"`trex prepare`"):
        require_simple_controller("sequence_evaluation_batches", "")
    check = _tranche_config_check(str(tmp_path / "missing.json"))
    assert "`trex prepare` and `trex approve`" in check.detail
    view = {"blinding_status": "blinded_pending_tau_freeze", "archive": "/a",
            "lambda_positive_results": {"totals": {"offered": 2}}}
    refusal = tau_operator.export_gate(view)
    assert "trex campaign tau-freeze --archive /a" in refusal
    assert "trex campaign tau-unblind-forfeit --archive /a" in refusal
