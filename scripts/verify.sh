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
set +e
NM_RAW=$(nm -u dist/prodfn_arm64 2>&1)
NM_RC=$?
set -e
if (( NM_RC != 0 )); then
  echo "FAIL: nm -u dist/prodfn_arm64 exited with rc=$NM_RC: $NM_RAW" >&2
  exit 1
fi
NM_OUT=$(printf '%s\n' "$NM_RAW" | grep -vi "no symbols" | grep -v '^[[:space:]]*$' || true)
if [[ -n "$NM_OUT" ]]; then
  echo "FAIL: external symbols found in dist/prodfn_arm64: $NM_OUT" >&2
  exit 1
fi
codesign -vvv dist/prodfn_arm64
NEON_CNT=$(otool -tvj dist/prodfn_arm64 | grep -c '\.2d')
echo "  OK dist/prodfn_arm64: ${BIN_BYTES} B, 0 external symbols (nm rc=0), codesign valid, ${NEON_CNT} NEON .2d opcodes"

echo "=== Gate 3: Compile matched Scalar-C and NEON-Intrinsics C baselines ==="
mkdir -p build
clang -O3 -mcpu=native -Wall -Wextra -Werror baselines/c/prodfn_c.c -lm -o build/prodfn_c
clang -O3 -mcpu=native -Wall -Wextra -Werror baselines/c/prodfn_c_simd.c -lm -o build/prodfn_c_simd
echo "  OK build/prodfn_c & build/prodfn_c_simd compiled cleanly (-O3 -mcpu=native -Wall -Wextra -Werror)"

echo "=== Gate 4: Strict pytest hygiene, parity (Class A/B/C), and safety suite ==="
"$PY" -m pytest -v tests/test_binary_hygiene.py tests/test_parity.py

echo "=== Gate 5: Verify benchmark artifacts, binary SHA-256, recomputed parity & README sync ==="
"$PY" - <<'PY'
import hashlib, json, math, pathlib, sys

root = pathlib.Path(".")
bench = json.loads((root / "data" / "benchmark_results.json").read_text(encoding="utf-8"))
readme = (root / "README.md").read_text(encoding="utf-8")

# 1. Verify shipped binary SHA-256 and size match benchmark_results.json
bin_path = root / "dist" / "prodfn_arm64"
actual_sha = hashlib.sha256(bin_path.read_bytes()).hexdigest()
actual_sz = bin_path.stat().st_size
assert bench["binary"]["sha256"] == actual_sha, (
    f"Binary SHA-256 mismatch: json={bench['binary']['sha256']} vs disk={actual_sha}"
)
assert bench["binary"]["total_bytes"] == actual_sz, (
    f"Binary size mismatch: json={bench['binary']['total_bytes']} vs disk={actual_sz}"
)

# 2. Independently recompute parity classes from raw numeric errors (never trust stored labels!)
def classify(err: float) -> str:
    if not math.isfinite(err):
        return "FAIL"
    if err < 1e-12:
        return "A"
    if err < 1e-8:
        return "B"
    if err < 1e-6:
        return "C"
    return "FAIL"

for est in ("OP", "LP", "ACF"):
    p = bench["parity"][est]
    ft = p["fixed_theta_eval"]
    recomp_rel = ft["err_q_abs_vs_python"] / abs(ft["q_obj_fixed_theta"])
    assert abs(recomp_rel - ft["err_q_rel_vs_python"]) < 1e-15, f"{est}: err_q_rel mismatch"
    recomp_cls = classify(max(ft["err_phi_vs_python"], recomp_rel, ft["err_markov_c_vs_python"]))
    assert recomp_cls == "A" and ft["parity_class"] == "A", f"{est}: fixed-theta Class A failed ({recomp_cls})"

    pe = p["point_estimate"]
    assert classify(pe["err_beta_vs_neon_c"]) == pe["parity_class_vs_neon_c"] == "A"
    assert classify(pe["err_beta_vs_python"]) == pe["parity_class_vs_python"] in ("A", "B", "C")
    assert classify(pe["err_beta_vs_scalar_c"]) == pe["parity_class_vs_scalar_c"] in ("A", "B", "C")

    bs = p["bootstrap_b500"]
    assert classify(bs["err_se_vs_neon_c"]) == bs["parity_class_vs_neon_c"] in ("A", "B", "C")
    assert classify(bs["err_se_vs_python"]) == bs["parity_class_vs_python"] in ("A", "B", "C")
    assert est in bench["benchmarks_b1000"], f"Missing benchmark {est}"

# 3. Verify ACF multi-start table present and contains both basins
ms = bench.get("acf_multistart", [])
assert len(ms) >= 2, "Missing acf_multistart sensitivity table in benchmark_results.json"
assert any(row["q_obj"] < 1e-12 for row in ms), "Expected zero-moment basin in acf_multistart"
assert any(1e-6 < row["q_obj"] < 1e-3 for row in ms), "Expected LP-init interior basin in acf_multistart"

# 4. Verify key README headline numbers match benchmark_results.json
assert f"{actual_sz:,} bytes" in readme, f"README missing binary size {actual_sz:,} bytes"
assert f"{bench['binary']['instruction_count']:,} instructions" in readme, "README missing instruction count"
assert f"{bench['binary']['neon_2d_count']} genuine" in readme, "README missing NEON .2d count"
for est in ("OP", "LP", "ACF"):
    arm_ms = bench["benchmarks_b1000"][est]["median_ms"]["arm64_neon"]
    assert f"{arm_ms:.2f} ms" in readme, f"README missing {est} ARM64 median {arm_ms:.2f} ms"

# 5. Verify PNG and strict LF endings
png = root / "assets" / "prodfn_benchmark.png"
assert png.exists() and png.stat().st_size > 20_000, "Missing or invalid assets/prodfn_benchmark.png"
for rel in ("data/chilean.csv", "data/manifest.json", "data/benchmark_results.json", "README.md"):
    raw = (root / rel).read_bytes()
    assert b"\r\n" not in raw, f"CRLF detected in {rel}"
print(
    f"  OK benchmark_results.json + prodfn_benchmark.png ({png.stat().st_size:,} B), "
    f"binary sha256={actual_sha[:16]}... matched, parity recomputed, README synced, all LF clean"
)
PY

echo "=== Gate 6: Self-contained local-CI & zero GitHub Actions workflows guard ==="
if [[ -d ".github/workflows" ]]; then
  echo "FAIL: .github/workflows must not exist (CI is strictly local)" >&2
  exit 1
fi
if find .github -type f \( -name '*.yml' -o -name '*.yaml' \) 2>/dev/null | grep -q .; then
  echo "FAIL: unexpected workflow YAML files found under .github" >&2
  exit 1
fi
echo "  OK zero .github/workflows (CI is strictly local)"

echo "ALL 6 GATES PASSED."
