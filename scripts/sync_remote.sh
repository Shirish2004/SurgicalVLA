#!/usr/bin/env bash
# Pull the remote 30k runs to this machine every INTERVAL seconds: logs, metrics and the newest
# checkpoint of each model (with optimizer state, so a run can resume elsewhere). Keeps the KEEP newest
# checkpoints locally (step_30000 is never pruned) and exits once both final checkpoints are here.
#   REMOTE=user@host nohup bash scripts/sync_remote.sh > results/plan/sync_remote.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
REMOTE=${REMOTE:?set REMOTE=user@host}
RDIR=${RDIR:-SurgicalVLA}           # repo path on the remote, relative to its home
INTERVAL=${INTERVAL:-600}
KEEP=${KEEP:-2}
MODELS=${MODELS:-"full smolvla"}
FINAL=step_30000
SSH=(ssh -o ControlMaster=auto -o ControlPath=/tmp/svla-sync-%r@%h -o ControlPersist=15m -o ServerAliveInterval=30)
RSYNC=(rsync -a --partial --timeout=300 -e "${SSH[*]}")

# copy remote paths into a local dir: rsync when the remote has it, else tar over ssh (no resume)
fetch() {  # local_dir remote_dir name...
    local dst=$1 rd=$2; shift 2
    if [ "$HAVE_RSYNC" = 1 ]; then
        "${RSYNC[@]}" "${@/#/$REMOTE:$rd/}" "$dst/" 2>/dev/null
    else
        "${SSH[@]}" "$REMOTE" "cd $rd 2>/dev/null && tar -cf - $* 2>/dev/null" | tar -C "$dst" -xf - 2>/dev/null
    fi
}

sync_model() {
    local m=$1 src=$RDIR/outputs/libero_spatial/${1}_30k/seed0 dst=outputs/libero_spatial/${1}_30k/seed0
    mkdir -p "$dst/checkpoints" results/plan/remote
    fetch "$dst" "$src" config.json run_info.json metrics.csv
    fetch results/plan/remote "$RDIR/results/plan" "${m}_30k.log"
    # newest checkpoint whose trainer_state.pt (written last) has been untouched for 2 min
    local newest
    newest=$("${SSH[@]}" "$REMOTE" "for d in \$(ls -d $src/checkpoints/step_* 2>/dev/null | sort -V -r); do
        f=\$d/trainer_state.pt; [ -f \$f ] && [ \$(( \$(date +%s) - \$(stat -c %Y \$f) )) -gt 120 ] && { echo \$d; break; }; done")
    [ -n "$newest" ] || { echo "  $m: no finished checkpoint yet"; return 1; }
    local name; name=$(basename "$newest")
    if [ -e "$dst/checkpoints/$name/.complete" ]; then
        echo "  $m: $name already here"
    elif fetch "$dst/checkpoints" "$(dirname "$newest")" "$name" && [ -s "$dst/checkpoints/$name/trainer_state.pt" ]; then
        touch "$dst/checkpoints/$name/.complete"; echo "  $m: synced $name"
        [ -x ~/.local/bin/notify ] && ~/.local/bin/notify "⬇️ remote ${m}_30k $name downloaded"
    else
        echo "  $m: $name copy incomplete, retrying next pass"
    fi
    ls -d "$dst"/checkpoints/step_* 2>/dev/null | sort -V | grep -v "/$FINAL\$" | head -n -"$KEEP" | xargs -r rm -rf
    [ -e "$dst/checkpoints/$FINAL/.complete" ]
}

while :; do
    echo "== $(date '+%F %T')"
    HAVE_RSYNC=0; "${SSH[@]}" "$REMOTE" "command -v rsync" >/dev/null 2>&1 && HAVE_RSYNC=1
    done_all=1
    for m in $MODELS; do sync_model "$m" || done_all=0; done
    df -h outputs/ | tail -1 | awk '{print "  local free: " $4}'
    if [ "$done_all" = 1 ]; then
        echo "== both final checkpoints synced"
        [ -x ~/.local/bin/notify ] && ~/.local/bin/notify "✅ remote 30k checkpoints downloaded"
        break
    fi
    sleep "$INTERVAL"
done
