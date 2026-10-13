#!/usr/bin/env bash
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
#
# Run one headless QGIS process with the harness driver (pyqgis_driver.py) as PYQGIS_STARTUP.
#
#   tst/integration/headless/run_qgis_offscreen.sh RUN_DIR/job.json
#
# The job file names the scenarios; the driver writes RUN_DIR/result.json and RUN_DIR/driver.log,
# and QGIS stdout/stderr go to RUN_DIR/qgis_stdout.log. pytest builds job files through
# tst/fixtures/_harness_qgis.py. Dev loop without pytest (stages the job, then calls this script):
#   python3 tst/fixtures/_harness_qgis.py /tmp/run1 environment canvas network_probe
#
# Recipe (verified on macOS arm64, pristine QGIS 3.44.9, 2026-09-27):
#   QT_QPA_PLATFORM=offscreen QT_ENABLE_HIGHDPI_SCALING=0 PYQGIS_STARTUP=<driver> \
#     gtimeout N arch -arm64 /Applications/QGIS.app/Contents/MacOS/QGIS --nologo --profile blank
# gtimeout is an x86_64 binary, so it goes first; arch -arm64 then forces the arm64 slice of the
# universal QGIS binary (from a shell it otherwise starts as x86_64).
# Without QT_ENABLE_HIGHDPI_SCALING=0 offscreen Qt scales by 100/96 and a 1024 px canvas grabs 1067 px.
#
# Environment (all optional):
#   QGIS_BIN            QGIS executable (macOS default /Applications/QGIS.app/Contents/MacOS/QGIS;
#                       Linux default: qgis on PATH)
#   HARNESS_TIMEOUT     seconds before the process is terminated (default 180; killed 10 s later)
#   QGIS_PROFILE        profile name (default blank)
#   QGIS_PROFILES_PATH  profiles root passed as --profiles-path (default: QGIS's own location).
#                       tst/fixtures/_harness_qgis.py passes a fresh RUN_DIR/profiles for every run
#                       (isolated profile, see "Keychain guard" below); 'blank' is the fallback.
#   HARNESS_DRIVER      PYQGIS_STARTUP script (default: pyqgis_driver.py beside this file). Feature
#                       scenarios should use the driver's scenario_modules hook instead.
#   HARNESS_DISPLAY     Linux only: offscreen (default) or xvfb (this script starts its own Xvfb on a
#                       free display, -displayfd, and stops and reaps it when QGIS exits). Both verified
#                       in the qgis/qgis ltr-noble and 4.2.3-trixie images (ci/lane_linux_docker.sh).
#   HARNESS_NOPLUGINS   1: start QGIS with --noplugins. _harness_qgis.run_qgis sets it for a deferred
#                       driver run (the scenarios run after QGIS's startup, which would otherwise load
#                       the enabled plugins; a sync run exits before that point).
#
# Isolation: QGIS starts under `env -i` with an allowlist, so no NXMNDR_*, credential, proxy or
# PYTHONPATH variable from the caller reaches it. PYTHONDONTWRITEBYTECODE=1 keeps Python from
# writing bytecode caches into the application bundle. Inside QGIS the driver redirects QSettings
# to RUN_DIR/settings, points tempfile at RUN_DIR/tmp and clears the project before any scenario.
#
# Keychain guard (macOS; plan revision 7). For a profile whose qgis-auth.db holds no master-password
# hash, QGIS 3.44 generates a random master password at startup and writes it into the user's login
# keychain, and under the offscreen platform it then waits forever for qtkeychain's completion
# (qgisapp.cpp:16794-16806, qgsauthmanager.cpp:3391-3471). Every fresh profile must therefore carry
#   [authentication]
#   generate-random-password-for-keychain=false
#   use_password_helper=false
#   [auth]
#   use_password_helper=false
# in <profile>/qgis.org/QGIS3.ini BEFORE its first launch (the [auth] line is the one QGIS 3.44.9
# actually reads for the password helper; measured, see _harness_hygiene.KEYCHAIN_LINES). The
# script refuses to start QGIS on macOS when the profile directory is missing, or when its
# QGIS3.ini lacks either required line and its qgis-auth.db holds no master-password hash (an
# existing profile such as 'blank' has one).
# _harness_qgis.write_isolated_profile() creates such a profile for every run.
#
# Exit status: the QGIS exit status when RUN_DIR/result.json exists (0 all scenarios ran, 1 some
# failed; 124/137 timeout), 2 for a preflight failure, 3 when QGIS left no result.json.
set -uo pipefail

die() { echo "run_qgis_offscreen: $*" >&2; exit 2; }

JOB=${1:-}
[ -n "$JOB" ] && [ -f "$JOB" ] || die "usage: $0 RUN_DIR/job.json (job file not found: '${JOB}')"
JOB=$(cd "$(dirname "$JOB")" && pwd)/$(basename "$JOB")
RUN_DIR=$(dirname "$JOB")
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DRIVER=${HARNESS_DRIVER:-$HERE/pyqgis_driver.py}
[ -f "$DRIVER" ] || die "driver not found: $DRIVER"

TIMEOUT=${HARNESS_TIMEOUT:-180}
PROFILE=${QGIS_PROFILE:-blank}
PROFILES_PATH=${QGIS_PROFILES_PATH:-}
LAUNCH=()
EXTRA_ENV=()

case "$(uname -s)" in
  Darwin)
    QGIS_BIN=${QGIS_BIN:-/Applications/QGIS.app/Contents/MacOS/QGIS}
    TIMEOUT_CMD=$(command -v gtimeout || true)
    [ -n "$TIMEOUT_CMD" ] || die "gtimeout not found (brew install coreutils)"
    LAUNCH=("$TIMEOUT_CMD" -k 10 "$TIMEOUT")
    # gtimeout is x86_64, so its children default to x86_64: name the architecture explicitly.
    # A universal QGIS runs arm64 on Apple silicon; an x86_64-only bundle (QGIS-LTR 3.40.5) runs
    # under Rosetta.
    if [ "$(sysctl -n hw.optional.arm64 2>/dev/null)" = "1" ]; then
      case " $(lipo -archs "${QGIS_BIN}" 2>/dev/null) " in
        *" arm64 "*) LAUNCH+=(arch -arm64) ;;
        *) LAUNCH+=(arch -x86_64) ;;
      esac
    fi
    PROFILE_ROOT=${PROFILES_PATH:-$HOME/Library/Application Support/QGIS/QGIS3}
    PROFILE_DIR="$PROFILE_ROOT/profiles/$PROFILE"
    [ -d "$PROFILE_DIR" ] || die "QGIS profile '$PROFILE' not found under '$PROFILE_ROOT/profiles'. \
A fresh profile blocks offscreen QGIS in master password setup; create it with the keychain lines \
(tst/fixtures/_harness_qgis.py write_isolated_profile) or set QGIS_PROFILE."
    INI="$PROFILE_DIR/qgis.org/QGIS3.ini"
    # in_section SECTION LINE: LINE appears inside [SECTION] of $INI.
    in_section() { awk -v s="[$1]" -v l="$2" '/^\[/{cur=$0} cur==s && $0==l {f=1} END{exit !f}' "$INI" 2>/dev/null; }
    # use_password_helper is read from [auth] (QgsSettings Section Auth), not [authentication]:
    # measured on QGIS 3.44.9, see KEYCHAIN_LINES in tst/fixtures/_harness_hygiene.py.
    if ! { in_section authentication 'generate-random-password-for-keychain=false' \
           && in_section auth 'use_password_helper=false'; }; then
      HASHES=0
      if [ -f "$PROFILE_DIR/qgis-auth.db" ]; then  # sqlite3 would create a missing file
        HASHES=$(sqlite3 -readonly "$PROFILE_DIR/qgis-auth.db" 'SELECT count(*) FROM auth_pass' 2>/dev/null || echo 0)
      fi
      [ "${HASHES:-0}" -gt 0 ] 2>/dev/null || die "QGIS profile '$PROFILE_DIR' has no master-password hash \
and its qgis.org/QGIS3.ini lacks generate-random-password-for-keychain=false and use_password_helper=false: \
QGIS would write a random master password into the login keychain and hang offscreen. Refusing to start."
    fi
    DISPLAY_MODE=offscreen
    ;;
  Linux)
    QGIS_BIN=${QGIS_BIN:-$(command -v qgis || true)}
    TIMEOUT_CMD=$(command -v timeout || true)
    [ -n "$TIMEOUT_CMD" ] || die "timeout not found (coreutils)"
    LAUNCH=("$TIMEOUT_CMD" -k 10 "$TIMEOUT")
    DISPLAY_MODE=${HARNESS_DISPLAY:-offscreen}
    if [ "$DISPLAY_MODE" = "xvfb" ]; then
      # Our own Xvfb rather than xvfb-run: xvfb-run signals its server at exit without waiting for it,
      # so the server outlived the run and the stray-process check stopped it after 38 tests
      # (qgis-headless run 36401732142, ltr-noble). -displayfd picks a free display without -a's race.
      command -v Xvfb >/dev/null || die "HARNESS_DISPLAY=xvfb but Xvfb is not installed"
      rm -f "$RUN_DIR/xvfb.display"
      Xvfb -displayfd 3 -screen 0 1280x1024x24 -nolisten tcp 3>"$RUN_DIR/xvfb.display" >"$RUN_DIR/xvfb.log" 2>&1 &
      XVFB_PID=$!
      # Stop and reap it whatever ends this script; KILL after the same 10 s grace as timeout -k.
      stop_xvfb() {
        kill -TERM "$XVFB_PID" 2>/dev/null || return 0
        for _ in $(seq 100); do kill -0 "$XVFB_PID" 2>/dev/null || break; sleep 0.1; done
        kill -KILL "$XVFB_PID" 2>/dev/null
        wait "$XVFB_PID" 2>/dev/null
      }
      trap stop_xvfb EXIT
      trap 'exit 143' TERM INT
      SECONDS=0
      until [ -s "$RUN_DIR/xvfb.display" ]; do
        kill -0 "$XVFB_PID" 2>/dev/null || die "Xvfb exited before it named a display: $(tail -n 5 "$RUN_DIR/xvfb.log")"
        [ "$SECONDS" -lt "$TIMEOUT" ] || die "Xvfb named no display within HARNESS_TIMEOUT ($TIMEOUT s)"
        sleep 0.1
      done
      EXTRA_ENV+=("DISPLAY=:$(head -n 1 "$RUN_DIR/xvfb.display")")
    else
      # Linux QGIS exits at startup when DISPLAY is unset, whatever QT_QPA_PLATFORM says ("QGIS starting
      # in non-interactive mode not supported": main.cpp:918 @final-3_44_9, :1034 @final-4_2_3). The
      # offscreen platform plugin never opens it, so a placeholder suffices (ci-linux-smoke [0]).
      EXTRA_ENV+=("DISPLAY=:0")
    fi
    # PYQGIS_STARTUP runs right after Py_Initialize, before QGIS prepends <prefix>/share/qgis/python
    # (checkSystemImports, qgspythonutilsimpl.cpp); qgis.org's QGIS 4 Debian packages install the
    # bindings only there (the images reach them through their own PYTHONPATH, which env -i drops).
    QGIS_PYTHON_DIR="$(cd "$(dirname "$(readlink -f "${QGIS_BIN:-/usr/bin/qgis}")")/.." 2>/dev/null && pwd)/share/qgis/python"
    [ -d "$QGIS_PYTHON_DIR/qgis" ] && EXTRA_ENV+=("PYTHONPATH=$QGIS_PYTHON_DIR")
    # QGIS 4 starts QtWebEngine, whose Chromium zygote exits the process as root without a sandbox
    # opt-out, before any Python runs (containers run as root; ci-linux-smoke [0]).
    [ "$(id -u)" = 0 ] && EXTRA_ENV+=("QTWEBENGINE_DISABLE_SANDBOX=1")
    mkdir -p "$RUN_DIR/xdg_runtime" && chmod 700 "$RUN_DIR/xdg_runtime"
    EXTRA_ENV+=("XDG_RUNTIME_DIR=$RUN_DIR/xdg_runtime")
    ;;
  *)
    die "unsupported platform $(uname -s)"
    ;;
esac
[ -n "${QGIS_BIN:-}" ] && [ -x "$QGIS_BIN" ] || die "QGIS executable not found: '${QGIS_BIN:-}' (set QGIS_BIN)"

QGIS_ARGS=(--nologo)
[ -n "$PROFILES_PATH" ] && QGIS_ARGS+=(--profiles-path "$PROFILES_PATH")
QGIS_ARGS+=(--profile "$PROFILE")
[ "${HARNESS_NOPLUGINS:-0}" = 1 ] && QGIS_ARGS+=(--noplugins)

mkdir -p "$RUN_DIR/tmp"
rm -f "$RUN_DIR/result.json"
QPA_ENV=()
[ "$DISPLAY_MODE" = "offscreen" ] && QPA_ENV=(QT_QPA_PLATFORM=offscreen)

env -i \
  HOME="$HOME" \
  USER="${USER:-}" \
  LOGNAME="${LOGNAME:-${USER:-}}" \
  PATH="${PATH:-/usr/bin:/bin:/usr/sbin:/sbin}" \
  LANG="${LANG:-en_US.UTF-8}" \
  TMPDIR="$RUN_DIR/tmp" \
  PYTHONDONTWRITEBYTECODE=1 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
  QT_ENABLE_HIGHDPI_SCALING=0 \
  PYQGIS_STARTUP="$DRIVER" \
  HARNESS_JOB="$JOB" \
  ${QPA_ENV[@]+"${QPA_ENV[@]}"} \
  ${EXTRA_ENV[@]+"${EXTRA_ENV[@]}"} \
  "${LAUNCH[@]}" "$QGIS_BIN" "${QGIS_ARGS[@]}" > "$RUN_DIR/qgis_stdout.log" 2>&1
rc=$?

if [ ! -f "$RUN_DIR/result.json" ]; then
  echo "run_qgis_offscreen: no result.json (QGIS exit $rc); see $RUN_DIR/qgis_stdout.log" >&2
  if [ "$rc" = "124" ] || [ "$rc" = "137" ]; then
    exit "$rc"
  fi
  exit 3
fi
echo "run_qgis_offscreen: QGIS exit $rc, result $RUN_DIR/result.json"
exit "$rc"
