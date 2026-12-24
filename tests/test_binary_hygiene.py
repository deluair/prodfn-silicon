"""Strict Mach-O binary hygiene, disassembly reg-31/NaN safety, arm64.py SP/XZR
separation, manifest SHA-256, and broad zero-personal-path/email leak checks
for prodfn-silicon.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import subprocess

import pytest

from silicon.arm64 import SP, XZR, Arm64Asm

ROOT = pathlib.Path(__file__).resolve().parents[1]
BIN = ROOT / "dist" / "prodfn_arm64"

BINARY_EXTS = {".rda", ".bin", ".jpg", ".jpeg", ".png", ".pyc", ".o"}
LEAK_RE = re.compile(
    r"/Users/[A-Za-z0-9_.-]+|/Volumes/[A-Za-z0-9_.-]+|C:\\\\Users\\\\[A-Za-z0-9_.-]+|"
    r"@gmail\.com|dotfiles/bin"
)


def test_binary_size_and_permissions() -> None:
    assert BIN.exists(), f"Missing binary: {BIN}"
    size = BIN.stat().st_size
    assert 0 < size <= 65536, f"Binary size {size} exceeds 65,536 B limit"
    assert (BIN.stat().st_mode & 0o111) != 0, "Binary is not executable"


def test_zero_external_symbols_nm_u() -> None:
    res = subprocess.run(["nm", "-u", str(BIN)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"nm -u failed: {res.stderr}"
    lines = [
        ln.strip()
        for ln in (res.stdout + "\n" + res.stderr).splitlines()
        if ln.strip() and "no symbols" not in ln.lower()
    ]
    assert len(lines) == 0, f"Found unexpected external symbols: {lines}"


def test_valid_adhoc_codesign() -> None:
    res = subprocess.run(["codesign", "-vvv", str(BIN)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"codesign verification failed: {res.stderr}"


def test_arm64_sp_xzr_distinct_in_mov_and_alu() -> None:
    """XZR and SP must never alias in Arm64Asm.mov() or immediate/register ALU helpers."""
    assert SP is not XZR

    asm_xzr = Arm64Asm()
    asm_xzr.mov(2, XZR)
    # ORR X2, XZR, XZR = 0xAA1F03E2
    assert asm_xzr.words == [0xAA1F03E2]

    asm_sp = Arm64Asm()
    asm_sp.mov(2, SP)
    # ADD X2, SP, #0 = 0x910003E2
    assert asm_sp.words == [0x910003E2]

    asm_err = Arm64Asm()
    with pytest.raises(ValueError, match="Ambiguous register 31"):
        asm_err.mov(2, 31)
    with pytest.raises(ValueError, match="SP and XZR"):
        asm_err.mov(SP, XZR)
    with pytest.raises(ValueError, match="SP, not XZR"):
        asm_err.add_imm(2, XZR, 8)
    with pytest.raises(ValueError, match="XZR, not SP"):
        asm_err.add(2, 3, SP)


def test_disassembly_neon_reg31_nan_and_x18_safety() -> None:
    dis = subprocess.check_output(["otool", "-tvj", str(BIN)], text=True)
    lines = [ln for ln in dis.splitlines() if ln.startswith("00000001")]
    assert len(lines) >= 200, "Disassembly unexpectedly short"

    neon_2d_lines = [ln for ln in lines if ".2d" in ln]
    assert len(neon_2d_lines) >= 40, f"Expected genuine 128-bit NEON .2d opcodes, got {len(neon_2d_lines)}"

    # Check ZERO fmaxnm / fminnm (NaN-swallowing max/min forbidden!)
    bad_fmaxnm = [ln for ln in lines if "fmaxnm" in ln or "fminnm" in ln]
    assert len(bad_fmaxnm) == 0, f"Forbidden NaN-swallowing fmaxnm/fminnm found: {bad_fmaxnm}"

    # Verify NaN-propagating fmax IS present
    fmax_lines = [ln for ln in lines if "\tfmax\t" in ln or " fmax " in ln]
    assert len(fmax_lines) >= 2, "Expected NaN-propagating fmax in convergence check"

    # Full reg-31 guard: no `mov xN, xzr`, no `sub ..., sp`, no `add ..., xM, sp`, no Darwin x18!
    reg31_bad = []
    x18_bad = []
    unordered_fp_branch = []
    prev_was_fcmp = False
    for ln in lines:
        low = ln.lower()
        parts = low.split("\t")
        if len(parts) < 3:
            continue
        mnem = parts[2].strip()
        ops = parts[3].strip() if len(parts) > 3 else ""

        if mnem == "mov" and "xzr" in ops:
            reg31_bad.append(ln)
        if mnem in ("sub", "subs", "add", "adds") and re.search(r",\s*sp(\s|$|,)", ops):
            op_list = [o.strip() for o in ops.split(",")]
            if len(op_list) >= 3 and op_list[2] == "sp":
                reg31_bad.append(ln)
        if re.search(r"\b[xw]18\b", ops):
            x18_bad.append(ln)
        if prev_was_fcmp and mnem in ("b.lt", "b.le"):
            unordered_fp_branch.append(ln)
        prev_was_fcmp = mnem == "fcmp"

    assert len(reg31_bad) == 0, f"Illegal reg-31 instructions found: {reg31_bad}"
    assert len(x18_bad) == 0, f"Darwin reserved x18 register used: {x18_bad}"
    assert len(unordered_fp_branch) == 0, f"Unordered b.lt/b.le after fcmp: {unordered_fp_branch}"


def test_pinned_manifest_hashes_readonly_and_gitattributes() -> None:
    manifest = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["n_obs"] == 2544 and manifest["n_firms"] == 497 and manifest["n_lag_pairs"] == 1944
    for rel_path, meta in manifest["files"].items():
        p = ROOT / rel_path
        assert p.exists(), f"Manifest file missing: {rel_path}"
        actual_bytes = p.stat().st_size
        actual_sha = hashlib.sha256(p.read_bytes()).hexdigest()
        assert actual_bytes == meta["bytes"], f"{rel_path}: byte mismatch {actual_bytes} != {meta['bytes']}"
        assert actual_sha == meta["sha256"], f"{rel_path}: sha256 mismatch {actual_sha} != {meta['sha256']}"

    gitattr = (ROOT / ".gitattributes").read_text(encoding="utf-8")
    assert "*.rda binary" in gitattr, ".gitattributes must mark *.rda as binary"


def test_zero_personal_leaks_and_zero_github_workflows() -> None:
    workflows_dir = ROOT / ".github" / "workflows"
    assert not workflows_dir.exists(), ".github/workflows must not exist (CI is local)"

    # Build dynamic host-user pattern without hardcoding any personal identifier in tracked source
    host_tokens = {
        tok
        for tok in (os.environ.get("USER", ""), pathlib.Path.home().name)
        if tok and len(tok) >= 4
    }
    host_re = re.compile(r"\b(?:" + "|".join(re.escape(t) for t in sorted(host_tokens)) + r")\b") if host_tokens else None

    leaks: list[str] = []
    for p in ROOT.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT)
        if any(part in {".git", ".venv", "__pycache__", "build", ".pytest_cache"} for part in rel.parts):
            continue
        if rel.parts[0] == "dist" or p.suffix.lower() in BINARY_EXTS:
            continue
        raw = p.read_bytes()
        if b"\x00" in raw[:4096]:
            continue
        text = raw.decode("utf-8", errors="ignore")
        for lineno, line in enumerate(text.splitlines(), start=1):
            if rel.as_posix() == "tests/test_binary_hygiene.py" and ("LEAK_RE" in line or "dotfiles/bin" in line):
                continue
            m = LEAK_RE.search(line)
            if m:
                leaks.append(f"{rel}:{lineno}: {m.group(0)}")
            if host_re is not None:
                hm = host_re.search(line)
                if hm:
                    leaks.append(f"{rel}:{lineno}: host-token({hm.group(0)})")
    assert len(leaks) == 0, f"Personal path/email/user leaks detected: {leaks}"
