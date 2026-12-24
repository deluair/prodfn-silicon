#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Resolve Python interpreter cleanly (works both inside local .venv and for external users)
if [[ -x "$ROOT/.venv/bin/python" ]]; then
  PY="$ROOT/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PY="$(command -v python3)"
else
  echo "ERROR: python3 not found" >&2
  exit 1
fi

echo "=== Gate 1: Read-only pinned dataset SHA-256 verification (data/manifest.json) ==="
"$PY" - <<'PY'
import hashlib, json, pathlib, sys
root = pathlib.Path(".")
manifest = json.loads((root / "data" / "manifest.json").read_text(encoding="utf-8"))
for rel, meta in manifest["files"].items():
    p = root / rel
    if not p.exists():
        print(f"FAIL: missing {rel}", file=sys.stderr)
        sys.exit(1)
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    sz = p.stat().st_size
    if h != meta["sha256"] or sz != meta["bytes"]:
        print(f"FAIL: {rel} mismatch ({sz} vs {meta['bytes']}, {h} vs {meta['sha256']})", file=sys.stderr)
        sys.exit(1)
    print(f"  OK {rel}: {sz:,} B sha256={h[:16]}...")
PY

echo "=== Gate 2: Build raw ARM64+NEON Mach-O binary & verify hygiene ==="
"$PY" silicon/build_prodfn.py
BIN_BYTES=$(stat -f%z dist/prodfn_arm64)
if (( BIN_BYTES > 65536 )); then
  echo "FAIL: dist/prodfn_arm64 is $BIN_BYTES B (> 65536 B)" >&2
  exit 1
fi
NM_OUT=$(nm -u dist/prodfn_arm64 2>&1 | grep -vi "no symbols" || true)
if [[ -n "$NM_OUT" ]]; then
  echo "FAIL: external symbols found in dist/prodfn_arm64: $NM_OUT" >&2
  exit 1
fi
codesign -vvv dist/prodfn_arm64
NEON_CNT=$(otool -tvj dist/prodfn_arm64 | grep -c '\.2d')
echo "  OK dist/prodfn_arm64: ${BIN_BYTES} B, 0 external symbols, codesign valid, ${NEON_CNT} NEON .2d opcodes"

echo "=== Gate 3: Compile matched Scalar-C and NEON-Intrinsics C baselines ==="
mkdir -p build
clang -O3 -mcpu=native -Wall -Wextra -Werror baselines/c/prodfn_c.c -lm -o build/prodfn_c
clang -O3 -mcpu=native -Wall -Wextra -Werror baselines/c/prodfn_c_simd.c -lm -o build/prodfn_c_simd
echo "  OK build/prodfn_c & build/prodfn_c_simd compiled cleanly (-O3 -mcpu=native -Wall -Wextra -Werror)"

echo "=== Gate 4: Strict pytest hygiene, parity (Class A/B/C), and safety suite ==="
"$PY" -m pytest -v tests/test_binary_hygiene.py tests/test_parity.py

echo "=== Gate 5: Verify benchmark artifacts & LF line endings ==="
"$PY" - <<'PY'
import json, pathlib, sys
root = pathlib.Path(".")
bench = json.loads((root / "data" / "benchmark_results.json").read_text(encoding="utf-8"))
for est in ("OP", "LP", "ACF"):
    p = bench["parity"][est]
    assert p["fixed_theta_eval"]["parity_class"] == "A", f"{est} Class A failed"
    assert est in bench["benchmarks_b1000"], f"Missing benchmark {est}"
png = root / "assets" / "prodfn_benchmark.png"
assert png.exists() and png.stat().st_size > 20_000, "Missing or invalid assets/prodfn_benchmark.png"
for rel in ("data/chilean.csv", "data/manifest.json", "data/benchmark_results.json"):
    raw = (root / rel).read_bytes()
    assert b"\r\n" not in raw, f"CRLF detected in {rel}"
print(f"  OK benchmark_results.json + prodfn_benchmark.png ({png.stat().st_size:,} B), all LF clean")
PY

echo "=== Gate 6: Local-CI & zero GitHub Actions workflows guard ==="
if [[ -d ".github/workflows" ]]; then
  echo "FAIL: .github/workflows must not exist (CI is strictly local)" >&2
  exit 1
fi
if [[ -x "$HOME/dotfiles/bin/gh-actions-cost-guard" ]]; then
  "$HOME/dotfiles/bin/gh-actions-cost-guard" .
else
  echo "  OK zero .github/workflows"
fi

echo "ALL 6 GATES PASSED."
