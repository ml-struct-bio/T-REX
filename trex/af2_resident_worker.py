"""Resident AF2 evaluation worker: one process per worker GPU slot, model loaded once.

Started by ``trex.backends.af2_resident`` with exactly the environment that
``prepare_af2_refilter_launch`` builds for a one-shot ``python -m trex.af2_refilter_runner``
worker. Each request carries that worker's runner argv (everything after ``-m
trex.af2_refilter_runner``) and is evaluated by calling the unchanged
``af2_refilter_runner.main()`` with that argv; ``colabdesign.mk_af_model`` -- the name
``main()`` imports to build its model -- is bound to :class:`ResidentModels`, which returns
the loaded model with fresh-process compiled state. The runner file and therefore the
evaluator provenance (``runner_files``) are those of the one-shot worker:

* compiled functions are keyed by ``(target_len, binder_len)``: ColabDesign bakes both
  into the jit trace (``af/loss.py`` ``tL,bL = self._target_len, self._binder_len``;
  ``af/inputs.py`` ``[:self._target_len]``) while ``jax.jit`` keys its cache by shapes only.
  A new key gets ColabDesign's own first-``prep_inputs`` build (``af/prep.py``
  ``_prep_model``); a known key reuses its functions.
* ``_prep_model`` sets ``subbatch_size`` once, from the first design (4 when the total
  length exceeds 384). When a fresh process would choose a different value for this
  design, the model is rebuilt (new ``mk_af_model``).

Protocol (one JSON object per line): requests ``{"id", "argv", "log_path"}`` on stdin;
responses ``{"id", "returncode", "restart", "restart_reason", "rss_bytes", ...}`` on the
original stdout. During a request file descriptors 1 and 2 point at that design's
``worker.log`` (as for a one-shot worker), otherwise at the server log (stderr at start).
After each design (also a failed one) and before its response, the server writes the
request's ``mode_file`` (``af2_evaluator_mode.txt`` in the design's output directory):
``mode=resident``, ``worker_pid``, ``worker_designs_served`` (including this design) and
``model_rebuilt`` (true when this design constructed a new ``mk_af_model``: the server's first
load, a constructor-spec change or a subbatch_size change).
The process exits after any non-zero design exit code (a crash is never reused) and when
its resident set exceeds ``--rss-limit-bytes`` after a design; it exits on stdin EOF.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import traceback

#: ``af/prep.py`` ``_prep_model``: subbatch_size=4 when sum(lengths) > 384, else None.
SUBBATCH_TOTAL_THRESHOLD = 384
SUBBATCH_SIZE = 4


def fresh_subbatch_size(target_len: int, binder_len: int):
    """The ``subbatch_size`` a fresh process's first ``prep_inputs`` would select."""
    return SUBBATCH_SIZE if target_len + binder_len > SUBBATCH_TOTAL_THRESHOLD else None


def input_lengths(prep_pdb, input_pdb: str, target_chain: str, binder_chain: str) -> tuple[int, int]:
    """(target_len, binder_len) exactly as ``_prep_binder`` counts them (redesign mode)."""
    targets, binders = target_chain.split(","), binder_chain.split(",")
    parsed = prep_pdb(input_pdb, chain=f"{target_chain},{binder_chain}",
                      ignore_missing=[True] * (len(targets) + len(binders)))
    chain = parsed["idx"]["chain"]
    return (int(sum((chain == c).sum() for c in targets)), int(sum((chain == c).sum() for c in binders)))


class ResidentModels:
    """``mk_af_model`` stand-in for ``af2_refilter_runner.main()`` in one resident process."""

    def __init__(self):
        self.constructor = None  # ColabDesign's own mk_af_model (the module name is rebound)
        self.model = None
        self.spec = None
        self.subbatch_size = None
        self.compiled: dict[tuple[int, int], dict] = {}
        self.request = None  # (input_pdb, target_chain, binder_chain) of the current design
        self.load_all_multimer = False  # the drawing profile: one model object holds all five
        self.expected = None
        self.events: list[str] = []
        self._native_prep = None

    def begin(self, input_pdb, target_chain: str, binder_chain: str, *, load_all_multimer: bool = False) -> None:
        self.request = (str(input_pdb), target_chain, binder_chain)
        self.load_all_multimer = load_all_multimer
        self.expected = None
        self.events = []

    def make(self, **spec):
        """Return the resident model for this design (called where main() builds one)."""
        from colabdesign.af.prep import prep_pdb  # type: ignore
        mk_af_model = self.constructor
        if self.request is None:
            raise RuntimeError("Resident AF2 model requested outside a design request")
        key = input_lengths(prep_pdb, *self.request)
        subbatch = fresh_subbatch_size(*key)
        if self.load_all_multimer and spec.get("use_multimer"):
            # Under the drawing profile every design names one of the five multimer models; the
            # runner passes it to predict(models=[...]), so a model change never rebuilds or recompiles.
            from .af2_models import MULTIMER_MODELS
            if not set(spec.get("model_names") or ()) <= set(MULTIMER_MODELS):
                raise RuntimeError("Resident AF2 model request names a non-multimer parameter set")
            spec = {**spec, "model_names": list(MULTIMER_MODELS)}
        spec_key = json.dumps(spec, sort_keys=True, default=str)
        if self.model is None or spec_key != self.spec or subbatch != self.subbatch_size:
            self.events.append("model_built" if self.model is None else
                               "model_rebuilt_spec" if spec_key != self.spec else "model_rebuilt_subbatch")
            self.model, self._native_prep = None, None
            self.compiled.clear()
            gc.collect()
            model = mk_af_model(**spec)
            self._native_prep = model.prep_inputs
            model.prep_inputs = self._prep_inputs
            self.model, self.spec, self.subbatch_size = model, spec_key, subbatch
        model = self.model
        if key in self.compiled:
            model._model = self.compiled[key]
            self.events.append("compiled_reused")
        else:
            # ColabDesign's _prep_model builds jitted functions when the model has none:
            # exactly the build a fresh process runs on its first prep_inputs.
            if hasattr(model, "_model"):
                del model._model
            self.events.append("compiled_new_key")
        self.expected = key
        return model

    def _prep_inputs(self, *args, **kwargs):
        self._native_prep(*args, **kwargs)
        model = self.model
        observed = (int(model._target_len), int(model._binder_len))
        if observed != self.expected or sum(model._lengths) != sum(observed):
            raise RuntimeError(f"Resident AF2 compiled-state key {self.expected} differs from prepared "
                               f"lengths {observed}; refusing to reuse compiled state")
        if model._cfg.model.global_config.subbatch_size != self.subbatch_size:
            raise RuntimeError("Resident AF2 subbatch_size differs from the fresh-process choice")
        self.compiled[observed] = model._model


def rss_bytes() -> int | None:
    try:
        with open("/proc/self/status") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        return None
    return None


def _exit_code(exc: SystemExit) -> int:
    """The interpreter's exit status for an uncaught SystemExit."""
    code = exc.code
    if code is None:
        return 0
    if isinstance(code, int):
        return code
    print(code, file=sys.stderr)
    return 1


def install_model_provider(community_root, models: ResidentModels) -> None:
    """Bind ``colabdesign.mk_af_model`` (imported by ``main()``) to the resident provider."""
    root = str(community_root)
    if root not in sys.path:
        sys.path.insert(0, root)  # as main() does before its own import
    import colabdesign  # type: ignore
    if models.constructor is None:
        models.constructor = colabdesign.mk_af_model
        colabdesign.mk_af_model = models.make


def run_request(request: dict, models: ResidentModels) -> int:
    """Run one design through ``af2_refilter_runner.main()``; return its process exit status."""
    from . import af2_refilter_runner as runner
    argv = [str(item) for item in request["argv"]]
    saved_path, saved_argv = list(sys.path), list(sys.argv)
    sys.argv = ["af2_refilter_runner", *argv]  # main() parses the command line, as in a one-shot worker
    try:
        args = runner._args()
        from .af2_models import CANDIDATE_HASH_MODEL_RULE, model_rule
        models.begin(args.input_pdb, args.target_chain, args.binder_chain, load_all_multimer=model_rule(
            getattr(args, "observation_profile", None)) == CANDIDATE_HASH_MODEL_RULE)
        install_model_provider(args.community_root, models)
        runner.main()
        return 0
    except SystemExit as exc:
        return _exit_code(exc)
    except BaseException:  # noqa: BLE001 - reported exactly like an uncaught exception
        traceback.print_exc()
        return 1
    finally:
        sys.path[:], sys.argv = saved_path, saved_argv


def serve(rss_limit_bytes: int) -> int:
    response_fd = os.dup(1)          # the controller's response pipe (not inherited by children)
    server_log_fd = os.dup(2)        # the server log
    os.dup2(server_log_fd, 1)
    models = ResidentModels()
    served = 0
    while True:
        line = sys.stdin.readline()
        if not line:
            return 0  # controller closed the request pipe
        if not line.strip():
            continue
        request = json.loads(line)
        sys.stdout.flush()
        sys.stderr.flush()
        log_fd = os.open(request["log_path"], os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        os.dup2(log_fd, 1)
        os.dup2(log_fd, 2)
        os.close(log_fd)
        try:
            returncode = run_request(request, models)
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(server_log_fd, 1)
            os.dup2(server_log_fd, 2)
        served += 1
        rss = rss_bytes()
        reason = None
        if returncode != 0:
            reason = f"design exit status {returncode}"
        elif rss is not None and rss > rss_limit_bytes:
            reason = f"rss {rss} bytes > limit {rss_limit_bytes}"
        model_rebuilt = any(event.startswith(("model_built", "model_rebuilt")) for event in models.events)
        if request.get("mode_file"):
            try:
                with open(request["mode_file"], "w") as handle:
                    handle.write(f"mode=resident\nworker_pid={os.getpid()}\nworker_designs_served={served}\n"
                                 f"model_rebuilt={str(model_rebuilt).lower()}\n")
            except OSError as exc:
                print(f"[af2_resident] mode file not written: {type(exc).__name__}: {exc}", flush=True)
        response = {"id": request["id"], "returncode": returncode, "restart": reason is not None,
                    "restart_reason": reason, "rss_bytes": rss, "designs_served": served,
                    "model_events": list(models.events), "compiled_keys": len(models.compiled),
                    "pid": os.getpid()}
        print(f"[af2_resident] {json.dumps(response, sort_keys=True)}", flush=True)
        try:
            os.write(response_fd, (json.dumps(response, sort_keys=True) + "\n").encode())
        except BrokenPipeError:
            return 0  # controller gone; the design's files are already written
        if reason is not None:
            return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rss-limit-bytes", type=int, required=True)
    args = parser.parse_args()
    sys.exit(serve(args.rss_limit_bytes))


if __name__ == "__main__":
    main()
