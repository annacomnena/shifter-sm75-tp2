#!/usr/bin/env bash
# Diagnose and fix apt connectivity on a host whose only route to the internet
# is a local HTTP proxy (Clash-style 127.0.0.1:7897).
#
# Why this exists: apt always runs as root, sudo drops http_proxy/https_proxy
# by default, and nothing under /etc/apt/apt.conf.d reads the environment. So
# apt goes direct while everything else works, and every source times out.
#
# Usage:
#   tools/check_apt.sh                  # read-only diagnosis
#   sudo tools/check_apt.sh --fix       # write the four fixes below
#
# Everything here is idempotent: re-running never duplicates config.

set -uo pipefail

PROXY_HOST="${PROXY_HOST:-127.0.0.1}"
PROXY_PORT="${PROXY_PORT:-7897}"
PROXY_URL="http://${PROXY_HOST}:${PROXY_PORT}/"
APT_PROXY_FILE="/etc/apt/apt.conf.d/95proxy"
SOURCES_DIR="/etc/apt/sources.list.d"

ok=0
fail=0

pass() { printf '\033[32m  PASS\033[0m  %s\n' "$1"; ok=$((ok + 1)); }
warn() { printf '\033[33m  WARN\033[0m  %s\n' "$1"; }
bad()  { printf '\033[31m  FAIL\033[0m  %s\n' "$1"; fail=$((fail + 1)); }
head_() { printf '\n\033[1m%s\033[0m\n' "$1"; }

# A read with a deadline; no rebuild of curl flags at every call site.
probe() {
    local url=$1 proxy_mode=${2:-proxy} code
    if [[ $proxy_mode == direct ]]; then
        code=$(timeout 12 curl -sS --noproxy '*' -o /dev/null -w '%{http_code}' "$url" 2>/dev/null)
    else
        code=$(timeout 18 curl -sS -x "$PROXY_URL" -o /dev/null -w '%{http_code}' "$url" 2>/dev/null)
    fi
    printf '%s' "${code:-TIMEOUT}"
}

head_ "1. Proxy reachability"
if ss -ltn 2>/dev/null | grep -qE "[:.]${PROXY_PORT}\b"; then
    pass "something is listening on ${PROXY_HOST}:${PROXY_PORT}"
else
    bad "nothing listens on ${PROXY_HOST}:${PROXY_PORT}; start Clash or fix PROXY_PORT"
fi

head_ "2. Environment proxy variables"
for name in http_proxy https_proxy HTTP_PROXY HTTPS_PROXY; do
    if [[ -n ${!name:-} ]]; then
        pass "${name}=${!name}"
    else
        warn "${name} is unset in this shell (apt does not read them anyway, see step 4)"
    fi
done

head_ "3. Does sudo keep the proxy?"
# Without sudo rights this test cannot run; report it as inconclusive rather
# than as a pass, because the result drives the fix choice.
if sudo -n true 2>/dev/null; then
    if sudo -n env 2>/dev/null | grep -qiE '^(http|https)_proxy='; then
        pass "sudo preserves proxy variables (not required after --fix)"
    else
        warn "sudo drops proxy variables; this is the bug, fixed by ${APT_PROXY_FILE}"
    fi
else
    warn "sudo needs a password here, so this check cannot run unattended"
fi

head_ "4. apt proxy configuration"
if [[ -r $APT_PROXY_FILE ]] && grep -q 'Acquire::' "$APT_PROXY_FILE" 2>/dev/null; then
    pass "${APT_PROXY_FILE} configures Acquire:: proxies"
    sed 's/^/         /' "$APT_PROXY_FILE"
else
    bad "${APT_PROXY_FILE} is missing; apt will go direct and every source will time out"
fi

head_ "5. Direct vs proxied reachability of the configured sources"
# Direct expects TIMEOUT: the host has no route except the proxy. Proxied
# expects 200/302. A bare repo root often answers 404 though, because apt
# appends its own path, so probe the URL apt would actually request:
#   flat repo (suite "/")        -> <uri>/Packages
#   dists repo (suite noble ...) -> <uri>/dists/<first-suite>/Release
# Everything is emitted as "file|uri|suite" so section 5 stays one pass.
collect_entries() {
    local f line uri suite rest
    for f in "${SOURCES_DIR}"/*.list; do
        [[ -f $f ]] || continue
        while IFS= read -r line; do
            [[ $line == deb\ * ]] || continue
            # "deb [opts] uri suite [components...]" -> uri, suite.
            # Parsing stays in bash because nested sed|awk here is where the
            # bracket-escaping bugs live.
            rest=${line#deb}
            rest=${rest#"${rest%%[![:space:]]*}"}
            if [[ $rest == \[* ]]; then
                rest=${rest#\[}
                rest=${rest#*\]}
                rest=${rest#"${rest%%[![:space:]]*}"}
            fi
            uri=${rest%%[[:space:]]*}
            rest=${rest#"$uri"}
            rest=${rest#"${rest%%[![:space:]]*}"}
            suite=${rest%%[[:space:]]*}
            [[ -n ${uri:-} ]] && printf '%s|%s|%s\n' "$(basename "$f")" "$uri" "${suite:-/}"
        done < <(sed -n '/^deb /p' "$f")
    done
    for f in "${SOURCES_DIR}"/*.sources; do
        [[ -f $f ]] || continue
        uri=$(sed -n 's/^URIs: *//p' "$f" | head -1 | cut -d, -f1)
        suite=$(sed -n 's/^Suites: *//p' "$f" | head -1 | awk '{print $1}')
        [[ -n ${uri:-} ]] && printf '%s|%s|%s\n' "$(basename "$f")" "$uri" "${suite:-/}"
    done
}

while IFS='|' read -r file uri suite; do
    base=${uri%/}
    if [[ $suite == "/" ]]; then
        target="${base}/Packages"
    else
        target="${base}/dists/${suite}/Release"
    fi
    direct=$(probe "$target" direct)
    proxied=$(probe "$target" proxy)
    if [[ $proxied == 200 || $proxied == 301 || $proxied == 302 ]]; then
        pass "${file}: ${suite} via proxy -> ${proxied} (direct: ${direct})"
    else
        bad "${file}: ${suite} via proxy -> ${proxied} (direct: ${direct}) [${target}]"
    fi
done < <(collect_entries)

head_ "6. Source-list problems not caused by the proxy"
tk="${SOURCES_DIR}/nvidia-container-toolkit.list"
if [[ -f $tk ]] && grep -qF '$(ARCH)' "$tk"; then
    bad "nvidia-container-toolkit.list uses the literal \$(ARCH), which apt never expands -> guaranteed 404"
else
    pass "nvidia-container-toolkit.list has no \$(ARCH) placeholder"
fi

orig="${SOURCES_DIR}/ubuntu.sources.curtin.orig"
if [[ -f $orig ]]; then
    bad "ubuntu.sources.curtin.orig is an installer backup that apt still parses; it re-adds archive.ubuntu.com (unreachable direct)"
else
    pass "no stray installer backup under ${SOURCES_DIR}"
fi

if compgen -G "${SOURCES_DIR}/*.disabled" >/dev/null; then
    warn "there are .disabled source files; apt ignores them, but they hide old configs"
else
    pass "no .disabled source files"
fi

# A .list entry without signed-by only trusts keys in trusted.gpg.d/, so a
# perfectly good key under keyrings/ is invisible and apt reports NO_PUBKEY.
# apt-get update still exits 0 with just a warning, which is why this needs an
# explicit check rather than relying on the update result.
missing_signed_by=0
for f in "${SOURCES_DIR}"/*.list; do
    [[ -f $f ]] || continue
    while IFS= read -r line; do
        [[ $line == deb\ * ]] || continue
        [[ $line == *signed-by* ]] && continue
        bad "$(basename "$f"): source has no signed-by, so an installed key under keyrings/ is ignored"
        missing_signed_by=$((missing_signed_by + 1))
    done < <(sed -n '/^deb /p' "$f")
done
(( missing_signed_by == 0 )) && pass "every .list source declares signed-by"

summary() { printf '\n%d passed, %d failed\n' "$ok" "$fail"; }

if [[ ${1:-} != --fix ]]; then
    summary
    if (( fail > 0 )); then
        printf '\nRe-run with "sudo %s --fix" to apply the fixes.\n' "$0"
    fi
    exit $(( fail > 0 ? 1 : 0 ))
fi

if [[ $EUID -ne 0 ]]; then
    echo "--fix needs root: sudo $0 --fix" >&2
    exit 2
fi

head_ "Applying fixes"
# 1. apt reads its own config, so this works regardless of sudo's env_keep.
write() {
    local path=$1 content=$2
    if [[ -f $path ]] && diff -q <(printf '%s' "$content") "$path" >/dev/null 2>&1; then
        echo "  unchanged  ${path}"
    else
        printf '%s' "$content" >"$path"
        echo "  wrote      ${path}"
        # apt.conf.d/95proxy holds no secrets, but keep it root-scoped anyway.
        chmod 644 "$path"
    fi
}
write "$APT_PROXY_FILE" "Acquire::http::Proxy  \"${PROXY_URL}\";
Acquire::https::Proxy \"${PROXY_URL}\";
"

# 2. The literal $(ARCH) placeholder is a hard 404.
if [[ -f $tk ]] && grep -qF '$(ARCH)' "$tk"; then
    sed -i 's/\$(ARCH)/amd64/g' "$tk"
    echo "  fixed      ${tk} (\$(ARCH) -> amd64)"
else
    echo "  unchanged  ${tk}"
fi

# 3. Installer backups get parsed as real sources.
if [[ -f $orig ]]; then
    rm -f "$orig"
    echo "  removed    ${orig}"
else
    echo "  unchanged  ${orig}"
fi

# 4. A .list entry without signed-by only trusts trusted.gpg.d/, so an installed
# key under keyrings/ stays invisible and apt reports NO_PUBKEY. Locate the key
# by the vendor host in the repo URI rather than hardcoding vendor file names.
fix_signed_by() {
    local f host key cand
    for f in "${SOURCES_DIR}"/*.list; do
        [[ -f $f ]] || continue
        grep -q 'signed-by' "$f" && continue
        # -E because BRE treats '?' as a literal, which leaves the scheme on.
        host=$(grep -m1 '^deb ' "$f" | grep -oE 'https?://[^/ ]+' | sed -E 's|https?://||')
        key=""
        case $host in
            packages.microsoft.com) key=/usr/share/keyrings/microsoft-edge.gpg ;;
            *)
                for cand in "/usr/share/keyrings/${host%%.*}-archive-keyring.gpg" \
                            "/usr/share/keyrings/${host%%.*}-keyring.gpg" \
                            "/etc/apt/keyrings/${host%%.*}.asc" \
                            "/etc/apt/keyrings/${host%%.*}.gpg"; do
                    [[ -f $cand ]] && { key=$cand; break; }
                done ;;
        esac
        if [[ -n $key && -f $key ]]; then
            if grep -q '^deb \[' "$f"; then
                sed -i "0,/^deb \[/{s|^deb \[|deb [signed-by=${key} |}" "$f"
            else
                sed -i "0,/^deb /{s|^deb |deb [signed-by=${key}] |}" "$f"
            fi
            echo "  fixed      $(basename "$f") (added signed-by=${key})"
        else
            echo "  manual     $(basename "$f") has no signed-by and no key found under keyrings/"
        fi
    done
}
fix_signed_by

head_ "Verifying with a real apt run"
if apt-get update -o Acquire::Retries=3; then
    pass "apt-get update succeeded"
else
    bad "apt-get update still fails; run 'apt-get update -o Debug::Acquire::http=true | head -40'"
fi

head_ "Launcher package availability"
apt-cache policy gh | sed 's/^/  /' || warn "apt-cache policy gh failed"

summary
exit $(( fail > 0 ? 1 : 0 ))
