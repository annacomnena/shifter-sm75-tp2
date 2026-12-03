#!/usr/bin/env bash
# GPU run guard: trip on any new Xid, crash, or timeout, and refuse further
# runs until a human clears the trip.
#
# Why this exists: 2026-11-30 an out-of-bounds kernel write (ssm_out fold width
# allocated by d, but 27B has inner=6144 > d=5120) produced five consecutive
# Xid 31 events and hung the whole machine. The machine is in a datacenter and
# a reboot is expensive. The lesson recorded then: a single OOB does not always
# fail immediately, so every run must be followed by a syslog check.
#
# Differences from ../../../ninfer/tools/safe_run.sh:
#   - Baseline is a timestamp, not an occurrence count. `grep -c` over syslog
#     drops sharply after logrotate, which made the old DELTA negative and
#     silently disabled the trip.
#   - Adds a wall-clock timeout, so a hung kernel cannot wedge the box.
#   - Writes a trip file on failure. Later runs refuse until --clear.
#   - Snapshots GPU state before and after.
#
# Usage:
#   tools/safe_run.sh "<description>" <command...>
#   tools/safe_run.sh --timeout 300 "<description>" <command...>
#   tools/safe_run.sh --clear            # clear a trip after investigating
#   tools/safe_run.sh --status           # print current trip state
#
# Exit codes: 0 clean, 99 new Xid, 98 trip already set, 124 timeout,
#             otherwise the command's own exit code.

set -uo pipefail

SYSLOG=${SYSLOG:-/var/log/syslog}
TRIP_FILE=${TRIP_FILE:-"$(dirname "${BASH_SOURCE[0]}")/../.gpu-trip"}
TIMEOUT=0

die() { printf 'error: %s\n' "$1" >&2; exit 2; }

show_status() {
    printf 'syslog:   %s\n' "$SYSLOG"
    if [[ -r $SYSLOG ]]; then
        printf 'xid total: %s\n' "$(grep -ac 'NVRM: Xid' "$SYSLOG" 2>/dev/null || echo 0)"
        printf 'xid last:  %s\n' "$(grep -a 'NVRM: Xid' "$SYSLOG" 2>/dev/null | tail -1 | cut -c1-32 | sed 's/^/           /')"
    else
        printf 'syslog not readable; Xid detection will be unreliable\n'
    fi
    if [[ -f $TRIP_FILE ]]; then
        printf 'TRIPPED:  %s\n' "$TRIP_FILE"
        sed 's/^/          /' "$TRIP_FILE"
    else
        printf 'no trip set\n'
    fi
}

# Xid rows newer than the marker. A timestamp beats a count: logrotate can
# shrink the count, but it cannot make a past event look newer than a marker.
xid_since() {
    local marker=$1
    [[ -r $SYSLOG ]] || { printf '0'; return; }
    grep -a 'NVRM: Xid' "$SYSLOG" 2>/dev/null | awk -v m="$marker" '{
        # ISO 8601 prefix: 2026-12-03T16:49:23.123456+08:00
        ts = substr($0, 1, 26)
        if (ts > m) n++
    } END { print n + 0 }'
}

xid_rows_since() {
    local marker=$1
    [[ -r $SYSLOG ]] || return 0
    grep -a 'NVRM: Xid' "$SYSLOG" 2>/dev/null | awk -v m="$marker" '{
        ts = substr($0, 1, 26)
        if (ts > m) print
    }'
}

marker_now() { date '+%Y-%m-%dT%H:%M:%S.%N'; }

trip() {
    local reason=$1
    {
        printf 'reason: %s\n' "$reason"
        printf 'time:   %s\n' "$(date '+%Y-%m-%dT%H:%M:%S%z')"
        printf 'command: %s\n' "${CMD_DISPLAY:-<none>}"
    } >"$TRIP_FILE" 2>/dev/null || printf 'warning: could not write %s\n' "$TRIP_FILE" >&2
    printf '\n!!! TRIPPED: %s !!!\n' "$reason" >&2
    printf 'Investigate syslog, then clear with: %s --clear\n' "${BASH_SOURCE[0]}" >&2
}

gpu_snapshot() {
    command -v nvidia-smi >/dev/null 2>&1 || return 0
    nvidia-smi --query-gpu=index,memory.used,memory.total,temperature.gpu,utilization.gpu,pstate \
        --format=csv,noheader "$@" 2>/dev/null | sed 's/^/    /'
}

case ${1:-} in
--status) show_status; exit 0 ;;
--clear)
    if [[ -f $TRIP_FILE ]]; then
        rm -f "$TRIP_FILE"
        printf 'trip cleared. Verify the most recent Xid rows are understood before running again.\n'
        grep -a 'NVRM: Xid' "$SYSLOG" 2>/dev/null | tail -3 | cut -c1-140 | sed 's/^/  /'
    else
        printf 'no trip to clear\n'
    fi
    exit 0 ;;
--timeout)
    shift
    [[ $# -ge 2 ]] || die "--timeout needs <seconds> then <description> then <command>"
    TIMEOUT=$1; shift ;;
-h | --help | "")
    sed -n '2,/^$/p' "${BASH_SOURCE[0]}" | sed 's/^# /  /; s/^#/  /'
    exit 0 ;;
esac

DESC=${1:-unnamed}
shift || die "missing command"
[[ $# -ge 1 ]] || die "missing command after description"

if [[ -f $TRIP_FILE ]]; then
    printf 'refusing to run: a previous run tripped the guard.\n' >&2
    sed 's/^/  /' "$TRIP_FILE" >&2
    printf 'Resolve it, then: %s --clear\n' "${BASH_SOURCE[0]}" >&2
    exit 98
fi

CMD_DISPLAY="$*"
BASE=$(marker_now)
BEFORE_TOTAL=$(grep -ac 'NVRM: Xid' "$SYSLOG" 2>/dev/null || echo 0)

printf '===[ %s ]===\n' "$DESC"
printf 'xid baseline: %s rows (marker %s)\n' "$BEFORE_TOTAL" "$BASE"
printf 'gpu before:\n'; gpu_snapshot

if [[ $TIMEOUT -gt 0 ]]; then
    timeout --signal=TERM --kill-after=30 "$TIMEOUT" "$@"
else
    "$@"
fi
RC=$?

sleep 2
AFTER_TOTAL=$(grep -ac 'NVRM: Xid' "$SYSLOG" 2>/dev/null || echo 0)
NEW=$(xid_since "$BASE")

printf 'gpu after:\n'; gpu_snapshot
printf 'exit code: %s | xid rows: %s -> %s | new: %s\n' \
    "$RC" "$BEFORE_TOTAL" "$AFTER_TOTAL" "$NEW"

if [[ $NEW -gt 0 ]]; then
    printf '\nnew Xid rows:\n'
    xid_rows_since "$BASE" | cut -c1-200 | sed 's/^/  /'
    trip "$NEW new Xid event(s) during: $DESC"
    exit 99
fi

if [[ $RC -eq 124 ]]; then
    trip "timeout after ${TIMEOUT}s during: $DESC"
    exit 124
fi

if [[ $RC -ne 0 ]]; then
    # A nonzero exit without an Xid is usually a plain test failure, so it is
    # reported rather than tripped. Tripping here would block every routine red
    # test run.
    printf '\n!!! command failed (rc=%s) but no new Xid !!!\n' "$RC" >&2
    exit "$RC"
fi

printf 'clean: no new Xid\n'
exit 0
