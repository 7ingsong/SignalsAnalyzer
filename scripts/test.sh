#!/bin/sh
# Test runner. Usage:
#   scripts/test.sh fast [cargo -p args...]  all tests except the slow OFDM sweeps (m6*), ~5 min
#   scripts/test.sh ofdm                     only the OFDM suites (m6*), ~12 min
#   scripts/test.sh all                      everything (~16 min on an idle machine)
# Always -j 4. Run one at a time on the machine.
set -e
if [ -f "$HOME/.cargo/env" ]; then . "$HOME/.cargo/env"; fi
mode=${1:-fast}; shift 2>/dev/null || true
targets() { for f in crates/*/tests/*.rs; do n=$(basename "$f" .rs); case $n in m6*) [ "$1" = ofdm ] && printf ' --test %s' "$n";; *) [ "$1" = fast ] && printf ' --test %s' "$n";; esac; done; }
case $mode in
  fast) exec cargo test -j 4 --workspace --lib --bins $(targets fast) "$@" ;;
  ofdm) exec cargo test -j 4 -p sa-analysis -p sa-cli $(targets ofdm) "$@" ;;
  all)  exec cargo test -j 4 --workspace --no-fail-fast "$@" ;;
  *) echo "usage: $0 fast|ofdm|all" >&2; exit 2 ;;
esac
