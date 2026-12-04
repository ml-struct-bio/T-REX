# How T-REX works

```mermaid
flowchart LR
  C[campaign.yaml, target files, runtime registry] --> S[trex prepare: validate and freeze]
  S --> P[Planner LLM]
  E[Evidence and history] --> P
  P --> B[Build and check candidates]
  B --> U[Supervisor LLM]
  E --> U
  U --> Q[Controller checks budget and queues work]
  Q --> X[GPU workers run design methods]
  X --> V[Canonical AF2 evaluation, SU and GPU-hour accounting]
  V --> E
  E --> R[trex status / trex report / trex readout]
```

- **Planner** reads the evidence (results, costs, method descriptions, target
  context) and writes up to four hypothesis cards per call. Each card proposes
  concrete jobs: a method family, its parameters and, for redesign, the parent design.
- **Build and check** resolves method settings and parent references into candidates.
  Admission checks the Supervisor’s requested leases against the current budget before queueing work.
- **Supervisor** ranks the candidates and issues typed actions: `continue` (launch
  a candidate with a GPU-hour and time lease), `extend` (more GPU time for a running
  job), `stop` (end a running job) and `evaluate_more` (send more of a job's designs
  to canonical AF2, or request an optional observation). Stopping the whole
  campaign is left to the operator.
- **Workers** run one job per GPU. While the LLMs deliberate, a free worker can
  start an admitted AF2 evaluation or a funded generation job from the queue.
  If the queue empties, the controller can repeat the setup behind the most recent
  confirmed new SU once. While a decision is being made or a failed decision waits to
  retry, free workers with nothing queued can then take copies of setups that produced a
  confirmed new SU in the last two hours: four per setup, plus four more for each new SU
  one of its copies finds. Both are subject to the budget. Only completed AF2
  evaluations (canonical AF2, or Complexa's own AF2 check for Complexa designs under the
  default profile) count toward strict success and SU. See [dispatch order and eligibility](running.md#controller-settings).

The LLMs cannot execute tools themselves. Every action is checked against the
budget ledger before it is committed; a rejected action commits nothing.
