# Extending T-REX

**Your own target.** Prepare a PDB, a constraint JSON, a residue map and a target
context, then copy the CD45 example and point it at them:
[configure a new target](new_target.md).

**A new design method.** A method is a plugin package under `plugins/` with a
`trex.backends` entry point, enabled per campaign with an execution contract.
[Adding a design method](adding_methods.md) builds a complete toy plugin:

```bash
trex-backend init --package --family my_method \
  --executable /path/to/native-cli --out-dir plugins/trex-my-method
# fill in method.json and adapter.py, commit, then:
uv pip install --python "$(command -v python)" -e plugins/trex-my-method
trex-backend list | grep my_method
# add my_method to run.enabled_families and its execution contract to the runtime
# registry; the registry must also reference a methods_runtime file: merge your
# plugin's entry into the existing one (adding_methods.md), never replace it
```

**Secondary goals.** The objective stays SU per worker GPU-hour; goals such as
affinity guide the LLMs without changing SU.
[Goals and objectives](goals.md) covers goals, diagnostics, goal-scoped claims
and how to inspect what the LLMs receive:

```yaml
# $CONFIG, the campaign file you prepare (goals.json: [{"id": "human_affinity", "description": "..."}])
variant:
  selected: target_goals          # su_only runs the same study without goals
  target_goals:
    secondary_goals: goals.json
```
