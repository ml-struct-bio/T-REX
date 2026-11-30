"""Authoritative allocation intervals are separate from native busy costs."""
import json
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from trex.execution import allocation_accounting as aa
from trex.tests.fixtures.sequence_tranches import make_ledger

@pytest.fixture(autouse=True)
def controlled_clock(monkeypatch):
 monkeypatch.setattr(aa.time,"time",lambda:1000.)

def adapter(tmp_path,total=48):
 return SimpleNamespace(ledger=make_ledger(tmp_path,total=total))

def row(job,start,end=None,gpus=4,state="RUNNING"):
 return {"job_id":str(job),"start":float(start),"end":end,
         "allocated_gpu_count":gpus,"state":state}

def begin(a,job,now,receipts,workers=4):
 return aa.begin(a,max_wall_h=12,worker_gpu_count=workers,allocated_gpu_count=4,
   deadline=now+12*3600,now=now,reader=lambda ident:receipts[ident],job_id=str(job))

def test_half_budget_then_new_job_excludes_gap_and_includes_cleanup(tmp_path):
 a=adapter(tmp_path);first=1000.
 receipts={"501":row("501",first)}
 value=begin(a,"501",first+60,receipts)
 assert value["elapsed_wall_h"]==pytest.approx(1/60)
 aa.pause(a,reason="SIGTERM",now=first+6*3600)
 paused=aa.summary(a.ledger.read(),now=first+30*3600)
 assert paused["allocated_gpu_h"]==24 and paused["provisional"]
 # Allocation cleanup consumes30seconds after the controller pause receipt.
 receipts["501"]=row("501",first,first+6*3600+30,state="CANCELLED")
 new_start=first+30*3600
 receipts["502"]=row("502",new_start)
 reopened=adapter(tmp_path)
 value=begin(reopened,"502",new_start+60,receipts)
 assert value["allocated_gpu_h"]==pytest.approx(24+4*90/3600)
 assert value["deadline"]==pytest.approx(new_start+6*3600-30)
 assert reopened.ledger.summary()["spent_gpu_h"]==0

def test_same_job_restart_reuses_one_interval_and_invalidates_old_owner(tmp_path):
 a=adapter(tmp_path);receipts={"501":row("501",1000)}
 initial=begin(a,"501",4600,receipts)
 old_revision=initial["authority_revision"]
 b=adapter(tmp_path);value=begin(b,"501",8200,receipts)
 assert value["allocated_gpu_h"]==8
 assert len(b.ledger.read()["allocation_accounting"]["allocations"])==1
 assert value["authority_revision"]>old_revision
 with pytest.raises(ValueError,match="another controller"):aa.validate_authority(a)
 assert aa.validate_authority(b)
 state=b.ledger.read()
 assert not aa.context_authorized(state,old_revision)
 assert aa.context_authorized(state,state["revision"])

def test_qwen_total_allocation_and_worker_busy_budgets_are_distinct(tmp_path):
 a=adapter(tmp_path,total=36);receipts={"501":row("501",1000)}
 begin(a,"501",1000,receipts,workers=3)
 value=aa.summary(a.ledger.read(),now=1000+6*3600)
 assert value["budget_gpu_h"]==48 and value["allocated_gpu_h"]==24
 assert value["worker_gpu_count"]==3 and a.ledger.summary()["total_gpu_h"]==36

def test_unknown_prior_end_is_not_zero_or_latest_guess(tmp_path):
 a=adapter(tmp_path);receipts={"501":row("501",1000)}
 begin(a,"501",1000,receipts);aa.pause(a,reason="signal",now=2000)
 receipts["502"]=row("502",5000)
 before=a.ledger.read()
 with pytest.raises(ValueError,match="has not ended"):begin(a,"502",5000,receipts)
 assert a.ledger.read()==before

def test_pause_blocks_new_authority_but_untracked_and_unbound_readers_stay_compatible(tmp_path):
 a=adapter(tmp_path);assert aa.validate_authority(a)
 assert aa.summary(a.ledger.read()) is None
 receipts={"501":row("501",1000)}
 begin(a,"501",1000,receipts)
 unbound=adapter(tmp_path);assert aa.validate_authority(unbound)
 aa.pause(a,reason="signal",now=2000)
 before=a.ledger.read()
 assert aa.pause(a,reason="again",now=9000)["paused_at"]==2000
 assert a.ledger.read()==before
 with pytest.raises(ValueError,match="paused"):aa.validate_authority(unbound)
 assert not aa.context_authorized(a.ledger.read(),a.ledger.read()["revision"])

def test_terminal_archive_is_not_reopened(tmp_path):
 a=adapter(tmp_path)
 a.ledger._mutate("fixture",{},lambda state:state.update(allocation_closed_at=1000))
 with pytest.raises(ValueError,match="Terminal"):
  begin(a,"501",1000,{"501":row("501",1000)})

def test_ambiguous_old_cost_cannot_initialize_as_zero(tmp_path):
 a=adapter(tmp_path)
 a.ledger._mutate("fixture",{},lambda state:state.update(allocation_deadline_epoch=10000))
 with pytest.raises(ValueError,match="Prior allocation accounting"):
  begin(a,"501",1000,{"501":row("501",1000)})

def test_scheduler_parser_selects_exact_array_allocation_and_does_not_add_typed_gpu_tres(monkeypatch):
 monkeypatch.delenv("SLURM_JOB_START_TIME",raising=False)
 output="501|500_1|COMPLETED|1000|2000|1000|gres/gpu=4,gres/gpu:h100=4\n501.batch|500_1.batch|COMPLETED|1000|2000|1000|gres/gpu=4\n502|500_2|COMPLETED|1000|2000|1000|gres/gpu=4\n"
 run=Mock(return_value=SimpleNamespace(returncode=0,stdout=output))
 monkeypatch.setattr(aa.subprocess,"run",run)
 value=aa.read_slurm("501",start=1000)
 assert value["allocated_gpu_count"]==4 and value["end"]==2000
 assert run.call_args.kwargs["env"]["SLURM_TIME_FORMAT"]=="%s"
 assert "-X" in run.call_args.args[0] and "--duplicates" in run.call_args.args[0]

def test_environment_fallback_is_current_only_and_requires_authoritative_dimensions(monkeypatch):
 monkeypatch.setenv("SLURM_JOB_ID","501");monkeypatch.setenv("SLURM_JOB_START_TIME","1000")
 monkeypatch.setenv("SLURM_GPUS","4")
 monkeypatch.setattr(aa.subprocess,"run",Mock(side_effect=OSError("lag")))
 assert aa.read_slurm("501")["start"]==1000
 with pytest.raises(ValueError,match="authoritative"):aa.read_slurm("500")
 with pytest.raises(ValueError,match="authoritative"):aa.read_slurm("501",start=999)

def test_local_allocation_deadline_and_total_budget_deadline_are_distinct(tmp_path):
 a=adapter(tmp_path);receipts={"501":row("501",1000)}
 value=aa.begin(a,max_wall_h=12,worker_gpu_count=4,allocated_gpu_count=4,
     deadline=1000+6*3600,now=1000,reader=lambda ident:receipts[ident],job_id="501")
 assert value["deadline"]==1000+6*3600
 assert value["budget_deadline"]==1000+12*3600

def test_ambiguous_scheduler_rows_do_not_fall_back_to_environment(monkeypatch):
 monkeypatch.setenv("SLURM_JOB_ID","501");monkeypatch.setenv("SLURM_JOB_START_TIME","1000")
 monkeypatch.setenv("SLURM_GPUS","4")
 output="501|501|RUNNING|1000|Unknown|1|gres/gpu=4\n"*2
 # Actual two identical receipt rows remain ambiguous rather than being guessed.
 monkeypatch.setattr(aa.subprocess,"run",Mock(return_value=SimpleNamespace(returncode=0,stdout=output)))
 with pytest.raises(ValueError,match="Ambiguous"):aa.read_slurm("501")


def test_same_allocation_restart_cannot_expand_its_existing_local_deadline(tmp_path):
 a=adapter(tmp_path);receipts={"501":row("501",1000)}
 first=aa.begin(a,max_wall_h=12,worker_gpu_count=4,allocated_gpu_count=4,
     deadline=10000,now=1000,reader=lambda ident:receipts[ident],job_id="501")
 restarted=begin(adapter(tmp_path),"501",2000,receipts)
 assert restarted["deadline"]==first["deadline"]==10000
 assert restarted["budget_deadline"]==first["budget_deadline"]

@pytest.mark.parametrize(("end","state","message"), [
 (2000,"RUNNING","contradicts"),
 (9000,"CANCELLED","exceeds current time"),
])
def test_contradictory_or_future_prior_end_cannot_reconcile(tmp_path,end,state,message):
 a=adapter(tmp_path);receipts={"501":row("501",1000)}
 begin(a,"501",1000,receipts);aa.pause(a,reason="signal",now=2000)
 receipts["501"]=row("501",1000,end,state=state)
 receipts["502"]=row("502",5000)
 before=a.ledger.read()
 with pytest.raises(ValueError,match=message):begin(a,"502",5000,receipts)
 assert a.ledger.read()==before


@pytest.mark.parametrize("paused",[False,True])
def test_terminal_summary_does_not_charge_post_allocation_gap(tmp_path,paused):
 a=adapter(tmp_path);receipts={"501":row("501",1000)}
 begin(a,"501",1000,receipts)
 if paused:aa.pause(a,reason="signal",now=2000)
 a.ledger._mutate("terminal_fixture",{},lambda state:state.update(allocation_closed_at=5000))
 state=a.ledger.read()
 early=aa.summary(state,now=9000)
 late=aa.summary(state,now=1000000)
 assert late==early
 assert late["allocated_gpu_h"]==pytest.approx(4*((2000 if paused else 5000)-1000)/3600)
 assert late["status"]=="closed" and late["provisional"]
 with pytest.raises(ValueError,match="Terminal"):aa.validate_authority(a)
 assert not aa.context_authorized(state,state["revision"])


def write_entry(tmp_path,receipt):
 root=tmp_path/"archive"
 directory=root/"allocation_receipts"
 directory.mkdir(parents=True,exist_ok=True)
 body={"schema":"trex.allocation-entry","job_id":receipt["job_id"],
       "start":float(receipt["start"]),"allocated_gpu_count":receipt["allocated_gpu_count"],
       "source":"scheduler_receipt"}
 path=directory/(aa.digest({"job_id":body["job_id"],"start":body["start"]})+".json")
 path.write_text(json.dumps({**body,"sha256":aa.digest(body)}))
 return root,path

def test_early_failed_allocation_receipt_is_charged_before_first_controller(tmp_path):
 receipts={"501":row("501",1000,1300,state="CANCELLED"),"502":row("502",9000)}
 root,_=write_entry(tmp_path,receipts["501"])
 write_entry(tmp_path,receipts["502"])
 a=adapter(tmp_path);a.archive=SimpleNamespace(root=root)
 value=begin(a,"502",9060,receipts)
 assert value["allocated_gpu_h"]==pytest.approx(4*360/3600)
 assert len(a.ledger.read()["allocation_accounting"]["allocations"])==2
 restarted=begin(a,"502",9120,receipts)
 assert restarted["allocated_gpu_h"]==pytest.approx(4*420/3600)
 assert len(a.ledger.read()["allocation_accounting"]["allocations"])==2
 assert value["budget_deadline"]==restarted["budget_deadline"]

def test_unknown_prior_early_receipt_end_cannot_be_ignored(tmp_path):
 receipts={"501":row("501",1000),"502":row("502",9000)}
 root,_=write_entry(tmp_path,receipts["501"])
 a=adapter(tmp_path);a.archive=SimpleNamespace(root=root)
 before=a.ledger.read()
 with pytest.raises(ValueError,match="has not ended"):begin(a,"502",9000,receipts)
 assert a.ledger.read()==before

def test_immutable_receipt_hash_and_frozen_gpu_count_are_checked(tmp_path):
 receipts={"501":row("501",1000)}
 root,path=write_entry(tmp_path,receipts["501"])
 a=adapter(tmp_path);a.archive=SimpleNamespace(root=root)
 value=json.loads(path.read_text());value["allocated_gpu_count"]=3
 path.write_text(json.dumps(value))
 with pytest.raises(ValueError,match="content hash"):begin(a,"501",1000,receipts)
 value["sha256"]=aa.digest({key:val for key,val in value.items() if key!="sha256"})
 path.write_text(json.dumps(value))
 with pytest.raises(ValueError,match="frozen campaign"):begin(a,"501",1000,receipts)


@pytest.mark.parametrize(("local_hours","remaining","interrupted","now_hours","expected"), [
 (12,0.0,True,12,True),
 (12,0.01,True,12-120/3600,False),
 (12,0.01,False,12-120/3600,True),
 (12,0.1,False,11,False),
 (6,24.0,False,6,False),
 (6,24.0,True,6,False),
 (6,0.0,True,6,True),
])
def test_budget_cutoff_distinguishes_true_exhaustion_and_shorter_allocation(
 local_hours,remaining,interrupted,now_hours,expected):
 facts={"deadline":1000+local_hours*3600,"budget_deadline":1000+12*3600,
        "remaining_gpu_h":remaining}
 assert aa.at_budget_cutoff(facts,120,interrupted=interrupted,
                            now=1000+now_hours*3600) is expected


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("explicit_start", [False, True])
def test_reused_cpu_job_is_filtered_before_resource_validation(monkeypatch, reverse, explicit_start):
    # sacct rows in which the job ID also names an older, unrelated job.
    old = "4001046|4001046|COMPLETED|1526793365|1526793425|60|billing=1,cpu=1,mem=2G,node=1"
    current = "4001046|4001046|RUNNING|1794757446|Unknown|648|billing=32,cpu=32,gres/gpu=2,mem=200G,node=1"
    rows = [old, current]
    if reverse:
        rows.reverse()
    monkeypatch.setenv("SLURM_JOB_ID", "4001046")
    monkeypatch.setenv("SLURM_JOB_START_TIME", "1794757446")
    monkeypatch.setenv("SLURM_GPUS", "2")
    monkeypatch.setattr(aa.subprocess, "run", Mock(return_value=SimpleNamespace(
        returncode=0, stdout="\n".join(rows))))
    if explicit_start:
        # Historical receipt reads must not depend on the current job's environment.
        monkeypatch.setenv("SLURM_JOB_ID", "999")
    value = aa.read_slurm("4001046", **({"start": 1794757446} if explicit_start else {}))
    assert value == {"job_id": "4001046", "start": 1794757446., "end": None,
                     "allocated_gpu_count": 2, "state": "RUNNING",
                     "source": "scheduler_receipt", "scheduler_job_id": "4001046",
                     "elapsed_seconds": 648}


@pytest.mark.parametrize(("state", "tres", "message"), [
    ("RUNNING", "cpu=32", "positive integer"),
    ("RUNNING", "gres/gpu=invalid", "GPU count is invalid"),
    ("RUNNING", "gres/gpu=2,gres/gpu:a100=3", "GPU counts disagree"),
    ("", "gres/gpu=2", "state is missing"),
])
def test_matching_receipt_error_is_not_hidden_by_valid_environment(monkeypatch, state, tres, message):
    monkeypatch.setenv("SLURM_JOB_ID", "501")
    monkeypatch.setenv("SLURM_JOB_START_TIME", "1000")
    monkeypatch.setenv("SLURM_GPUS", "2")
    output = f"501|501|{state}|1000|Unknown|10|{tres}\n"
    monkeypatch.setattr(aa.subprocess, "run", Mock(return_value=SimpleNamespace(returncode=0, stdout=output)))
    with pytest.raises(ValueError, match=message):
        aa.read_slurm("501")


def test_current_allocation_lag_does_not_use_historical_cpu_row(monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "501")
    monkeypatch.setenv("SLURM_JOB_START_TIME", "1000")
    monkeypatch.setenv("SLURM_GPUS", "2")
    old = "501|501|COMPLETED|100|200|100|billing=1,cpu=1\n"
    monkeypatch.setattr(aa.subprocess, "run", Mock(return_value=SimpleNamespace(returncode=0, stdout=old)))
    assert aa.read_slurm("501") == {
        "job_id": "501", "start": 1000., "end": None, "allocated_gpu_count": 2,
        "state": "RUNNING", "source": "current_scheduler_environment"}
    with pytest.raises(ValueError, match="authoritative"):
        aa.read_slurm("501", start=999)


def test_reused_id_without_allocation_start_remains_ambiguous(monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    output = ("501|501|COMPLETED|100|200|100|gres/gpu=4\n"
              "501|501|RUNNING|1000|Unknown|10|gres/gpu=4\n")
    monkeypatch.setattr(aa.subprocess, "run", Mock(return_value=SimpleNamespace(returncode=0, stdout=output)))
    with pytest.raises(ValueError, match="Ambiguous"):
        aa.read_slurm("501")


def test_reused_slurm_ids_resume_with_exact_cost_once(tmp_path, monkeypatch):
    first_start = 1794757446.
    next_start = first_start + 86400
    outputs = {
        "4001046": ("4001046|4001046|COMPLETED|1526793365|1526793425|60|cpu=1\n"
                    f"4001046|4001046|RUNNING|{first_start}|Unknown|60|gres/gpu=2\n"),
        "4001047": ("4001047|4001047|COMPLETED|1526793365|1526793433|68|cpu=1\n"
                    f"4001047|4001047|RUNNING|{next_start}|Unknown|60|gres/gpu=2\n"),
    }
    def sacct(command, **kwargs):
        return SimpleNamespace(returncode=0, stdout=outputs[command[command.index("-j") + 1]])
    monkeypatch.setattr(aa.subprocess, "run", sacct)
    monkeypatch.setenv("SLURM_JOB_ID", "4001046")
    monkeypatch.setenv("SLURM_JOB_START_TIME", str(first_start))
    monkeypatch.setenv("SLURM_GPUS", "2")
    a = adapter(tmp_path, total=24)
    aa.begin(a, max_wall_h=12, worker_gpu_count=2, allocated_gpu_count=2,
             deadline=first_start + 43200, now=first_start + 60)
    aa.pause(a, reason="SIGTERM", now=first_start + 600)
    outputs["4001046"] = outputs["4001046"].splitlines()[0] + "\n" + (
        f"4001046|4001046|CANCELLED|{first_start}|{first_start + 684}|684|gres/gpu=2\n")
    monkeypatch.setenv("SLURM_JOB_ID", "4001047")
    monkeypatch.setenv("SLURM_JOB_START_TIME", str(next_start))
    reopened = adapter(tmp_path, total=24)
    first = aa.begin(reopened, max_wall_h=12, worker_gpu_count=2, allocated_gpu_count=2,
                     deadline=next_start + 43200, now=next_start + 60)
    again = aa.begin(reopened, max_wall_h=12, worker_gpu_count=2, allocated_gpu_count=2,
                     deadline=next_start + 43200, now=next_start + 120)
    assert first["allocated_gpu_h"] == pytest.approx(2 * (684 + 60) / 3600)
    assert again["allocated_gpu_h"] == pytest.approx(2 * (684 + 120) / 3600)
    assert first["budget_deadline"] == again["budget_deadline"] == next_start + 43200 - 684
    allocations = reopened.ledger.read()["allocation_accounting"]["allocations"]
    assert len(allocations) == 2
    assert {value["start"] for value in allocations.values()} == {first_start, next_start}
    assert reopened.ledger.summary()["spent_gpu_h"] == 0
