#!/usr/bin/env bash
# Local orchestrator (git-bash on Windows). Reserves a flex-start v6e-1 (trying the allowed zones in order),
# syncs the repo, runs setup, launches scripts/tpu_train.sh detached, polls every 5 min and, if the flex
# session dies or hits its deadline, starts a new session and relaunches (train.py resumes from latest.pt).
#   bash scripts/tpu_run_model.sh configs/eps_cosine.yaml 100000 [hours=9]
# Env: RESUME_TEST=1 runs scripts/tpu_resume_test.sh on the first session before the long run.
#      ATTACH_SID=<id> monitors an existing session (relaunches only if no train.py is running there).
#      ZONES="..." overrides the zone order.  ON_DEMAND=1 uses --on-demand (only with Kuo's explicit OK).
#      FLEX_WAIT_MAX=<s> exit 3 after this long without flex capacity (default 7200).
# Exit: 0 DONE | 2 training failed | 3 no flex capacity for > 2 h | 4 setup/sync failed repeatedly.
# Logs: docs/tpu_logs/<name>_orchestrator.log ; spend lines appended to docs/spend.log.
set -uo pipefail
cd "$(dirname "$0")/.."
CFG="$1"; STEPS="$2"; HOURS="${3:-9}"
PY=.venv/Scripts/python; ECE=.venv/Scripts/ece661.exe
NAME=$($PY -c "import sys,yaml;print(yaml.safe_load(open(sys.argv[1]))['name'])" "$CFG")
SSH="ssh -F $HOME/.ssh/ece661_config -o ConnectTimeout=20 -o BatchMode=yes -o ServerAliveInterval=30"
ZONES="${ZONES:-europe-west4-a us-east5-a us-east5-b us-central1-b southamerica-west1-a}"
OUT=/mnt/group/kuo/ece661-diffusion
mkdir -p docs/tpu_logs
OLOG=docs/tpu_logs/${NAME}_orchestrator.log; SPEND=docs/spend.log
log(){ echo "$(date -u +%FT%TZ) [$NAME] $*" | tee -a "$OLOG"; }
mask(){ sed 's/sk-[A-Za-z0-9_-]*/sk-***/g'; }
SID=""; HOST=""; UNAVAIL_SINCE=""
# ON_DEMAND=1 passes --on-demand ($2.70/h, no preemption). Only with Kuo's explicit OK (given 2026-11-13 for v_linear/cfg).
if [ "${ON_DEMAND:-0}" = "1" ]; then ODFLAG="--on-demand"; KIND="ON-DEMAND"; else ODFLAG=""; KIND="flex-start"; fi

record_spend(){ $ECE compute list 2>&1 | mask | grep -E "^$SID" | sed "s/^/$(date -u +%FT%TZ) $NAME /" | tee -a "$SPEND" >> "$OLOG"; }
stop_session(){ if [ -n "$SID" ]; then $ECE compute stop "$SID" 2>&1 | mask >> "$OLOG"; sleep 20; record_spend; fi; SID=""; }

wait_ready(){               # running + ssh works, within 25 min
  for i in $(seq 1 50); do
    line=$($ECE compute list 2>&1 | mask | grep -E "^$SID" || true)
    state=$(echo "$line" | awk '{print $4}')
    case "$state" in
      running) if $SSH "$HOST" true 2>/dev/null; then log "session $SID running, ssh ok ($HOST)"; return 0; fi ;;
      failed|ended) log "session $SID state=$state while waiting: $line"; return 1 ;;
    esac
    sleep 30
  done
  return 1
}

start_session(){            # sets SID/HOST; returns 1 when no zone has flex capacity
  for z in $ZONES; do
    log "reserving ${KIND} v6e-1 for ${HOURS}h in $z"
    out=$($ECE compute start --shape v6e-1 --hours "$HOURS" --purpose project --zone "$z" --yes $ODFLAG 2>&1 | mask)
    echo "$out" >> "$OLOG"
    SID=$(echo "$out" | grep -oE '^Id: +[a-f0-9]{16}' | awk '{print $2}')
    if [ -n "$SID" ]; then
      HOST="ece661-${SID:0:8}"
      echo "$(date -u +%FT%TZ) $NAME START $z $KIND $(echo "$out" | grep -oE 'Reserves \$[0-9.]+|has \$[0-9.]+ left after this, of \$[0-9.]+' | tr '\n' ' ')" | tee -a "$SPEND" >> "$OLOG"
      if wait_ready; then return 0; fi
      log "session $SID never became reachable"; stop_session
    else
      log "zone $z: $(echo "$out" | grep -iE 'exhaust|error|unavail|denied|budget' | head -1 | cut -c1-160)"
    fi
  done
  return 1
}

launch(){                   # sync, then ONE detached VM-side chain: setup && train. 1 = infra failure, 2 = resume test failed
  # The chain runs under setsid on the VM, so once sync has finished nothing depends on the laptop staying alive
  # (on 2026-11-04 the laptop-side orchestrator died between setup and launch and left two VMs idle).
  if $SSH "$HOST" "pgrep -f '[t]rain.py --config $CFG|[t]pu_chain_$NAME' >/dev/null" 2>/dev/null; then
    log "train.py / setup chain for $CFG is already running on $HOST; attaching without relaunch"; return 0
  fi
  bash scripts/sync_to_tpu.sh "$HOST" >> "$OLOG" 2>&1 || return 1
  if [ "${RESUME_TEST:-0}" = "1" ]; then
    $SSH "$HOST" 'cd ~/ece661-diffusion && bash scripts/tpu_setup.sh' >> "$OLOG" 2>&1 || return 1
    log "running short resume test"
    $SSH "$HOST" 'cd ~/ece661-diffusion && bash scripts/tpu_resume_test.sh' > docs/tpu_logs/${NAME}_resume_test.log 2>&1
    tail -n 3 docs/tpu_logs/${NAME}_resume_test.log | tee -a "$OLOG"
    grep -q "RESUME TEST OK" docs/tpu_logs/${NAME}_resume_test.log || { log "resume test FAILED"; return 2; }
    RESUME_TEST=0
  fi
  # $0 of the chain shell is tpu_chain_<name> so it can be found with pgrep; tpu_train.sh itself holds a flock.
  timeout 120 $SSH -n "$HOST" "cd ~/ece661-diffusion && mkdir -p ~/logs && rm -f ~/logs/setup_$NAME.failed && setsid -f bash -c 'bash scripts/tpu_setup.sh > ~/logs/setup_$NAME.log 2>&1 && exec bash scripts/tpu_train.sh $CFG $STEPS; echo SETUP_FAILED > ~/logs/setup_$NAME.failed' tpu_chain_$NAME > /dev/null 2>&1 < /dev/null; sleep 3; pgrep -f '[t]pu_chain_$NAME|[t]rain.py --config $CFG' >/dev/null && echo launched" >> "$OLOG" 2>&1 || return 1
  log "setup+training chain launched on $HOST (training resumes if latest.pt exists)"
}

status_remote(){ timeout 90 $SSH -n "$HOST" "cat $OUT/runs/$NAME/status ~/logs/setup_$NAME.failed 2>/dev/null | tr -d '
'; echo -n ' | '; tail -n 1 ~/logs/$NAME.log 2>/dev/null || tail -n 1 ~/logs/setup_$NAME.log 2>/dev/null | cut -c1-120"; }

if [ -n "${ATTACH_SID:-}" ]; then   # monitor an already running session instead of reserving a new one
  SID="$ATTACH_SID"; HOST="ece661-${SID:0:8}"; log "attaching to existing session $SID ($HOST)"
fi
while true; do
  [ -n "$SID" ] || until start_session; do
    [ -z "$UNAVAIL_SINCE" ] && UNAVAIL_SINCE=$(date +%s)
    waited=$(( $(date +%s) - UNAVAIL_SINCE ))
    if [ "$waited" -gt "${FLEX_WAIT_MAX:-7200}" ]; then log "no flex capacity for $((waited/60)) min: STOP (exit 3; --on-demand only with Kuo's OK)"; exit 3; fi
    log "no flex capacity in any zone (waiting $((waited/60)) min so far); retry in 10 min"; sleep 600
  done
  UNAVAIL_SINCE=""
  rc=0; launch || rc=$?
  if [ "$rc" = 2 ]; then stop_session; exit 2; fi
  if [ "$rc" != 0 ]; then
    log "launch failed, retrying once after 60 s"; sleep 60
    launch || { log "launch failed twice"; stop_session; exit 4; }
  fi
  fails=0
  while true; do
    sleep 300
    st=$(status_remote 2>/dev/null) || st=""
    if [ -z "$st" ]; then
      fails=$((fails+1))
      line=$($ECE compute list 2>&1 | mask | grep -E "^$SID" || true); state=$(echo "$line" | awk '{print $4}')
      log "ssh failed ($fails), session state=${state:-unknown}"
      if [ "$state" != "running" ] || [ "$fails" -ge 6 ]; then
        log "session $SID lost ($line); will start a new one and resume"; stop_session; break
      fi
      continue
    fi
    fails=0
    log "$st"
    case "$st" in
      DONE*)   log "training DONE"; stop_session; exit 0 ;;
      FAILED*) log "training FAILED; see $OUT/runs/$NAME/train.log"; $SSH "$HOST" "tail -n 40 ~/logs/$NAME.log" >> "$OLOG" 2>&1; stop_session; exit 2 ;;
      SETUP_FAILED*) log "VM setup FAILED"; $SSH "$HOST" "tail -n 40 ~/logs/setup_$NAME.log" >> "$OLOG" 2>&1; stop_session; exit 4 ;;
    esac
  done
done
