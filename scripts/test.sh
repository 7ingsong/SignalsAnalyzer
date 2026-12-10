#!/bin/sh
# Test runner. Usage:
#   scripts/test.sh fast [cargo -p args...]  all tests except the OFDM sweeps (m6*) and slow sweeps (slow_*), ~5 min
#   scripts/test.sh ofdm                     only the OFDM suites (m6*), ~12 min
#   scripts/test.sh slow                     only the slow signal sweeps (slow_*.rs), release build
#   scripts/test.sh all                      everything (~16 min on an idle machine)
# Always -j 4. Run one at a time on the machine.
set -e
if [ -f "$HOME/.cargo/env" ]; then . "$HOME/.cargo/env"; fi
mode=${1:-fast}; shift 2>/dev/null || true
targets() { for f in crates/*/tests/*.rs; do n=$(basename "$f" .rs); case $n in m6*) [ "$1" = ofdm ] && printf ' --test %s' "$n";; slow_*) [ "$1" = slow ] && printf ' --test %s' "$n";; *) [ "$1" = fast ] && printf ' --test %s' "$n";; esac; done; true; }
case $mode in
  fast) exec cargo test -j 4 --workspace --lib --bins $(targets fast) "$@" ;;
  ofdm) exec cargo test -j 4 -p sa-analysis -p sa-cli $(targets ofdm) "$@" ;;
  slow) t=$(targets slow); [ -n "$t" ] || { echo "no slow_* test files"; exit 0; }; exec cargo test -j 4 --release --workspace $t "$@" ;;
  all)  exec cargo test -j 4 --workspace --no-fail-fast "$@" ;;
  *) echo "usage: $0 fast|ofdm|slow|all" >&2; exit 2 ;;
esac
