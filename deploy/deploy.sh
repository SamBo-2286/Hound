#!/usr/bin/env bash
# deploy.sh - HOUND brain -> body deploy gate
# Usage: deploy.sh [--expect STRING] [--skip-camera] [--rollback] [-h]
#   --expect STRING  fail unless STRING appears in the built chunks (proves your change shipped)
#   --skip-camera    skip the camera preflight and camera checks (only when camera work is not involved)
#   --rollback       restore the previous release on the body and exit
# Exit: 0 verified (TV check still needed) | 1 build | 2 ssh or usage | 3 camera preflight
#       4 ship/swap failed (rolled back) | 5 verify failed (rolled back) | 6 camera broke after deploy
set -uo pipefail

BODY="ollie@10.0.0.2"
BODY_DIR="/opt/ollie-body/hound-next"
SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=10)
REPO="$(cd "$(dirname "$0")/../body/hound-next" && pwd)"
ITEMS=(app components lib public .next node_modules package.json pnpm-lock.yaml
       next.config.js next.config.mjs tsconfig.json postcss.config.mjs next-env.d.ts DEPLOY_INFO
       voice-bridge.py OTTO-GUIDE.md otto-prompt.txt bin scripts)
ITEMS_CSV=$(IFS=,; echo "${ITEMS[*]}")
EXPECT=""; SKIP_CAMERA=0; DO_ROLLBACK=0; KIOSK_OK=1
fails=0; camfails=0

while [ $# -gt 0 ]; do
  case "$1" in
    --expect)
      [ -n "${2:-}" ] || { echo "--expect needs a value"; exit 2; }
      EXPECT="$2"; shift ;;
    --skip-camera) SKIP_CAMERA=1 ;;
    --rollback) DO_ROLLBACK=1 ;;
    -h|--help) awk 'NR>1 && /^#/ {print; next} NR>1 {exit}' "$0"; exit 0 ;;
    *) echo "unknown argument: $1"; exit 2 ;;
  esac
  shift
done

LOGDIR="$HOME/hound-deploy-logs"; mkdir -p "$LOGDIR"
LOG="$LOGDIR/deploy-$(date +%Y%m%d-%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

ssh_b() { ssh "${SSH_OPTS[@]}" "$BODY" "$@"; }
ok()  { printf '  ok: %s\n' "$1"; }
die() { printf '  FAIL: %s\n' "$2"; exit "$1"; }
q()   { printf '%q ' "$@"; }   # quote arguments safely for the remote shell

remote_swap() {  # $1 = tarball path on body
  ssh_b "bash -s -- $(q "$BODY_DIR" "$1" "$ITEMS_CSV")" <<'EOF'
set -e
dir="$1"; tgz="$2"; items="${3//,/ }"
cd "$dir"
rm -rf .prev; mkdir .prev; : > .prev/.started
systemctl --user stop hound-next
for i in $items; do
  if [ -e "$i" ]; then mv "$i" .prev/; fi
done
tar -xzf "$tgz"
rm -f "$tgz"
# voice-bridge.py is packaged from the repo root but the service expects it at /opt/ollie-body/
[ -e "voice-bridge.py" ] && cp voice-bridge.py /opt/ollie-body/voice-bridge.py
# bin/ directory: copy motion-alert.py to body bin dir
if [ -d "bin" ]; then
  mkdir -p /opt/ollie-body/bin
  [ -e "bin/motion-alert.py" ] && cp bin/motion-alert.py /opt/ollie-body/bin/motion-alert.py
  chmod +x /opt/ollie-body/bin/motion-alert.py
fi
# voice-bridge.py is a Python service — must restart to pick up changes
[ -e "/opt/ollie-body/voice-bridge.py" ] && systemctl --user restart hound-voice-bridge || true
systemctl --user start hound-next
EOF
}

remote_rollback() {
  ssh_b "bash -s -- $(q "$BODY_DIR")" <<'EOF'
set -e
cd "$1"
if [ ! -e .prev/.started ]; then echo "no previous release to restore"; exit 9; fi
systemctl --user stop hound-next || true
for p in .prev/* .prev/.[!.]*; do
  [ -e "$p" ] || continue
  n=$(basename "$p")
  [ "$n" = ".started" ] && continue
  rm -rf "./$n"
  mv "$p" .
done
rm -rf .prev
systemctl --user start hound-next
EOF
}

remote_verify() {  # $1 = expect string (may be empty)
  ssh_b "bash -s -- $(q "$BODY_DIR" "$1")" <<'EOF'
cd "$1"
echo "build_id=$(cat .next/BUILD_ID 2>/dev/null)"
echo "sha=$(grep '^sha=' DEPLOY_INFO 2>/dev/null | cut -d= -f2)"
for s in hound-next hound-voice-bridge detector hound-mjpeg; do
  echo "svc_$s=$(systemctl --user is-active $s)"
done
echo "http=$(curl -s -o /dev/null -w '%{http_code}' http://localhost:3000/)"
chunk=$(curl -s http://localhost:3000/ | grep -o '/_next/static/[^"]*\.js' | head -1)
if [ -n "$chunk" ]; then echo "chunk_found=yes"; else echo "chunk_found=no"; fi
echo "chunk_http=$(curl -s -o /dev/null -w '%{http_code}' "http://localhost:3000$chunk")"
if [ -n "$2" ]; then echo "expect_hits=$(grep -rlF -- "$2" .next/static/chunks .next/server 2>/dev/null | wc -l)"; fi
echo "feed=$(curl -s -m 3 http://127.0.0.1:8084/ | wc -c)"
echo "ffmpeg=$(pgrep -c ffmpeg)"
EOF
}

restart_kiosk() {  # works whether chromium-kiosk is a user unit or a system unit
  if ssh_b "systemctl --user cat chromium-kiosk >/dev/null 2>&1"; then
    ssh_b "systemctl --user restart chromium-kiosk"
  elif ssh_b "systemctl cat chromium-kiosk >/dev/null 2>&1"; then
    ssh_b "sudo -n /usr/bin/systemctl restart chromium-kiosk"
  else
    return 1
  fi
}

rollback_all() {
  remote_rollback || return 1
  restart_kiosk || echo "  warn: kiosk not restarted after rollback; reload the TV page by hand"
  return 0
}

run_verify() {  # sets fails and camfails
  local out i
  fails=0; camfails=0; out=""
  for i in $(seq 1 20); do   # wait up to ~20s for the app to come up
    out=$(remote_verify "$EXPECT")
    [ "$(printf '%s\n' "$out" | sed -n 's/^http=//p')" = "200" ] && break
    sleep 1
  done
  get() { printf '%s\n' "$out" | sed -n "s/^$1=//p"; }
  chk() { if [ "$2" = "$3" ]; then ok "$1"; else printf '  FAIL: %s (got "%s", want "%s")\n' "$1" "$2" "$3"; fails=$((fails+1)); fi; }
  camchk() { if [ "$2" = "$3" ]; then ok "$1"; else printf '  FAIL: %s (got "%s", want "%s")\n' "$1" "$2" "$3"; camfails=$((camfails+1)); fi; }
  [ -n "${BUILD_ID:-}" ] && chk "BUILD_ID on body" "$(get build_id)" "$BUILD_ID"
  [ -n "${SHA:-}" ]      && chk "git sha on body" "$(get sha)" "$SHA"
  chk "hound-next active" "$(get svc_hound-next)" active
  chk "voice-bridge active" "$(get svc_hound-voice-bridge)" active
  chk "page returns 200" "$(get http)" 200
  chk "page references a JS chunk" "$(get chunk_found)" yes
  chk "served JS chunk returns 200" "$(get chunk_http)" 200
  if [ -n "$EXPECT" ]; then
    if [ "$(get expect_hits)" -ge 1 ] 2>/dev/null; then
      ok "expected string is in the chunks on the body"
    else
      echo '  FAIL: expected string not in body chunks'; fails=$((fails+1))
    fi
  fi
  if [ "$SKIP_CAMERA" -eq 0 ]; then
    camchk "detector active" "$(get svc_detector)" active
    camchk "mjpeg active" "$(get svc_hound-mjpeg)" active
    if [ "$(get feed)" -gt 100000 ] 2>/dev/null; then
      ok "camera feed $(get feed) bytes"
    else
      echo "  FAIL: camera feed small ($(get feed) bytes)"; camfails=$((camfails+1))
    fi
    camchk "one ffmpeg process" "$(get ffmpeg)" 1
  fi
}

echo "[1/6] preflight"
ssh_b true || die 2 "cannot ssh to body with the key"
ok "ssh key login works"
if [ "$DO_ROLLBACK" -eq 1 ]; then
  echo "ROLLBACK requested"
  rollback_all || die 4 "rollback failed"
  BUILD_ID=""; SHA=""; run_verify
  if [ "$fails" -eq 0 ]; then echo "rolled back and verified"; exit 0; fi
  die 5 "rolled back but verify failed"
fi
if [ "$SKIP_CAMERA" -eq 0 ]; then
  feed=$(ssh_b "curl -s -m 3 http://127.0.0.1:8084/ | wc -c")
  [ "${feed:-0}" -gt 100000 ] 2>/dev/null || die 3 "camera feed is dead (${feed:-0} bytes). Fix MJPEG first, or use --skip-camera"
  ok "camera feed alive ($feed bytes)"
fi

echo "[2/6] build on brain"
cd "$REPO" || die 1 "repo not found: $REPO"
SHA=$(git rev-parse --short HEAD); BRANCH=$(git rev-parse --abbrev-ref HEAD)
if [ -n "$(git status --porcelain --untracked-files=no -- .)" ]; then DIRTY=dirty; else DIRTY=clean; fi
echo "  branch=$BRANCH sha=$SHA tree=$DIRTY"
for f in next.config.js next.config.mjs; do
  if [ -e "$f" ] && ! git ls-files --error-unmatch "$f" >/dev/null 2>&1; then
    echo "  warn: $f is not tracked by git, so this build cannot be reproduced from the commit"
  fi
done
npx tsc --noEmit || die 1 "type check failed"
ok "type check"
rm -rf .next
pnpm build || die 1 "build failed"
BUILD_ID=$(cat .next/BUILD_ID 2>/dev/null) || die 1 "no BUILD_ID after build"
ok "build $BUILD_ID"
if [ -n "$EXPECT" ]; then
  grep -rlF -- "$EXPECT" .next/static/chunks .next/server >/dev/null 2>&1 || die 1 "expected string not in built chunks: $EXPECT"
  ok "expected string is in built chunks"
fi

echo "[3/6] package"
printf 'sha=%s\nbranch=%s\ntree=%s\nbuild_id=%s\ntime=%s\n' "$SHA" "$BRANCH" "$DIRTY" "$BUILD_ID" "$(date -Is)" > DEPLOY_INFO
present=(); for i in "${ITEMS[@]}"; do [ -e "$i" ] && present+=("$i"); done
TGZ="/tmp/hound-deploy-$SHA-$$.tgz"
tar -czf "$TGZ" --exclude='.next/cache' "${present[@]}" || die 1 "tar failed"
ok "package $(du -h "$TGZ" | cut -f1)"

echo "[4/6] ship"
RTGZ="/tmp/hound-deploy-$SHA.tgz"
scp "${SSH_OPTS[@]}" "$TGZ" "$BODY:$RTGZ" || die 4 "scp failed (nothing changed on body)"
rm -f "$TGZ"
ok "shipped"

echo "[5/6] swap (previous release kept in $BODY_DIR/.prev)"
if ! remote_swap "$RTGZ"; then
  echo "  swap failed, rolling back"
  if rollback_all; then die 4 "swap failed, rolled back"; else die 4 "swap failed AND rollback failed"; fi
fi
if restart_kiosk; then ok "swapped, kiosk restarted"; else KIOSK_OK=0; echo "  WARN: swapped, but the kiosk was NOT restarted"; fi

echo "[6/6] verify"
run_verify
if [ "$fails" -gt 0 ]; then
  echo "  verify failed, journal tail:"; ssh_b "journalctl --user -u hound-next -n 15 --no-pager"
  echo "  rolling back"
  if rollback_all; then die 5 "verify failed, rolled back"; else die 5 "verify failed AND rollback failed"; fi
fi
if [ "$camfails" -gt 0 ]; then die 6 "deployed, but camera checks failed (not rolled back)"; fi
echo
echo "=== DEPLOYED  sha=$SHA ($DIRTY)  build=$BUILD_ID ==="
if [ "$KIOSK_OK" -eq 0 ]; then echo "WARNING: kiosk was not restarted. Reload the TV page before testing."; fi
echo "AWAITING TV CHECK. Undo with: bash $0 --rollback"
exit 0
