#!/bin/bash
# Watchdog for scripts/own_composites.py: restarts it if it died, or if it has gone
# STALE_MIN minutes without writing to the log (stuck on a connection sleep/wake broke).
# Meant to run periodically via launchd (see own_composites_watchdog.plist) so closing
# and reopening the laptop self-heals the job instead of leaving it hung.
set -uo pipefail
cd "$(dirname "$0")/.."

PIDFILE=data/interim/own_composites.pid
LOG=data/interim/own_composites.log
# own_composites.py now bounds each block at HARD_TIMEOUT=1800s (30 min) itself, in its own
# subprocess, and only prints once a block finishes -- so a healthy run can go that long with no
# log output. STALE_MIN must stay comfortably above HARD_TIMEOUT or this fires on normal blocks,
# not just truly stuck ones; it is now just a backstop for the orchestrator itself hanging.
STALE_MIN=40

alive() {
  [ -f "$PIDFILE" ] || return 1
  pid=$(cat "$PIDFILE")
  kill -0 "$pid" 2>/dev/null && ps -p "$pid" -o command= | grep -q own_composites.py
}

stale() {
  [ -f "$LOG" ] || return 1
  age=$(( $(date +%s) - $(stat -f %m "$LOG") ))
  [ "$age" -gt $((STALE_MIN * 60)) ]
}

if alive && ! stale; then
  exit 0
fi

if alive; then
  echo "$(date '+%F %T') watchdog: proceso $(cat "$PIDFILE") sin avanzar hace >${STALE_MIN} min, lo mato" >> "$LOG"
  kill -9 "$(cat "$PIDFILE")" 2>/dev/null
  sleep 2
else
  echo "$(date '+%F %T') watchdog: el proceso no está corriendo, lo relanzo" >> "$LOG"
fi

# a block's own subprocess (own_composites.py --one ...) is meant to die with its parent, but a
# kill -9 above only kills the orchestrator itself -- clean up any orphan left running past it.
orphans=$(pgrep -f "own_composites.py --one" 2>/dev/null)
if [ -n "$orphans" ]; then
  echo "$(date '+%F %T') watchdog: mato huérfanos: $orphans" >> "$LOG"
  echo "$orphans" | xargs kill -9 2>/dev/null
fi

nohup .venv/bin/python scripts/own_composites.py 2018 2025 >> "$LOG" 2>&1 &
newpid=$!
echo $newpid > "$PIDFILE"
sleep 3
kill -0 "$newpid" 2>/dev/null || echo "$(date '+%F %T') watchdog: el relanzo ($newpid) murió al instante, se reintenta en el próximo ciclo" >> "$LOG"
