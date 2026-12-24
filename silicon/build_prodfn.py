#!/usr/bin/env python3
"""Raw ARM64 + 128-bit NEON FP64 Mach-O builder for OP (1996), LP (2003), and ACF (2015)
production function estimation with deterministic SplitMix64 firm-clustered block bootstrap.

Zero compiler, zero assembler, zero linker, zero libc/libm calls.
Emits standalone ad-hoc signed Mach-O executable at `dist/prodfn_arm64`.
"""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from silicon.arm64 import FP, LR, SP, Arm64Asm
from silicon.macho import emit_macho_arm64
from silicon.runtime_helpers import (
    emit_exit,
    emit_mmap_anon,
    emit_open_lseek_mmap_ro_subroutine,
    emit_print_f64_subroutine,
    emit_print_u64_subroutine,
    emit_write_file_subroutine,
    emit_write_literal,
)

# Binary ABI constants
MAGIC_IN = 0x31304E46444F5250   # "PRODFN01"
MAGIC_OUT = 0x313054554F445250  # "PRDOUT01"

# Context struct offsets from x19 (all 8-byte aligned, <= 768 bytes)
CTX_IN_PTR = 0
CTX_IN_SIZE = 8
CTX_OUT_PATH = 16
CTX_METHOD = 24
CTX_N = 32
CTX_G = 40
CTX_N_LAG = 48
CTX_K1 = 56
CTX_N_FREE = 64
CTX_N_STATE = 72
CTX_D = 80
CTX_B = 88
CTX_SEED = 96
CTX_MAX_ITER = 104
CTX_FLAGS = 112
CTX_STEP = 120
CTX_XTOL = 128
CTX_FTOL = 136

CTX_P_THETA0 = 144
CTX_P_OBS_FIRM = 152
CTX_P_LAG_CUR = 160
CTX_P_LAG_PREV = 168
CTX_P_Y = 176
CTX_P_X1 = 184
CTX_P_X_PROD = 192
CTX_P_Z = 200

CTX_P_X_CUR = 208
CTX_P_X_PREV = 216
CTX_P_Y_CUR = 224
CTX_P_LAG_FIRM = 232
CTX_P_FIRM_MULT = 240
CTX_P_W_OBS = 248
CTX_P_W_LAG = 256
CTX_P_TMP_N = 264
CTX_P_XTWX = 272
CTX_P_XTWY = 280
CTX_P_GAMMA = 288
CTX_P_PHI = 296
CTX_P_PHI_CUR = 304
CTX_P_PHI_PREV = 312
CTX_P_Y_CLEAN_CUR = 320
CTX_P_OMEGA = 328
CTX_P_OMEGA_LAG = 336
CTX_P_W_ACF = 344
CTX_P_SIMPLEX = 352
CTX_P_FVALS = 360
CTX_P_NM_WORK = 368
CTX_P_OUT_BUF = 376
CTX_OUT_BUF_LEN = 384
CTX_W_TOT = 392
CTX_CUR_DIM = 400
CTX_CUR_N_ITER = 408
CTX_CUR_Q_OBJ = 416
CTX_MARKOV_C = 424  # 424, 432, 440, 448 (4 x f64)
CTX_T_START = 456
CTX_T_END = 464
CTX_CNTFRQ = 472
CTX_P_MAT4 = 480
CTX_P_MATD = 488
CTX_P_BETA_TMP = 496

# Active-row compaction & per-firm Stage-1 Gram acceleration fields
CTX_CUR_N_LAG = 504      # active lag count (N_lag on full sample, N_act on bootstrap)
CTX_P_CUR_X_CUR = 512    # active X_cur (col stride = N_lag)
CTX_P_CUR_X_PREV = 520   # active X_prev (col stride = N_lag)
CTX_P_CUR_Y_CUR = 528    # active Y_cur
CTX_P_CUR_Z = 536        # active Z (col stride = N_lag)
CTX_P_CUR_W_LAG = 544    # active w_lag
CTX_P_CUR_LAG_CUR = 552  # active lag_cur indices
CTX_P_CUR_LAG_PREV = 560 # active lag_prev indices

CTX_P_ACT_X_CUR = 568
CTX_P_ACT_X_PREV = 576
CTX_P_ACT_Y_CUR = 584
CTX_P_ACT_Z = 592
CTX_P_ACT_W_LAG = 600
CTX_P_ACT_LAG_CUR = 608
CTX_P_ACT_LAG_PREV = 616

CTX_USE_FIRM_GRAM = 624  # 1 if per-firm Stage-1 Gram is active
CTX_GRAM_STRIDE = 632    # K1*(K1+1)/2 + K1
CTX_P_FIRM_GRAM = 640    # G * gram_stride f64
CTX_P_TRI_BUF = 648      # gram_stride f64
CTX_SIZE = 768


def _emit_alloc_from_cursor(asm: Arm64Asm, cursor_reg: int, bytes_reg: int, ctx_off: int) -> None:
    """Align cursor up to 16 bytes, store into [x19, #ctx_off], advance cursor by bytes_reg."""
    asm.add_imm(cursor_reg, cursor_reg, 15)
    asm.lsr_imm(cursor_reg, cursor_reg, 4)
    asm.lsl_imm(cursor_reg, cursor_reg, 4)
    asm.str(cursor_reg, 19, ctx_off)
    asm.add(cursor_reg, cursor_reg, bytes_reg)


def _emit_check_f64_finite_reg(asm: Arm64Asm, d_reg: int, tmp1: int, tmp2: int, tmp3: int, fail_lbl: str) -> None:
    """Branch to fail_lbl if d_reg is NaN or +/-Inf (IEEE-754 exponent == 0x7FF)."""
    asm.fmov_x_d(tmp1, d_reg)
    asm.lsr_imm(tmp1, tmp1, 52)
    asm.movz(tmp2, 0x7FF)
    asm.and_reg(tmp3, tmp1, tmp2)
    asm.cmp(tmp3, tmp2)
    asm.b_cond("eq", fail_lbl)


def _emit_check_f64_array_finite(asm: Arm64Asm, fn_label: str = "_check_finite_arr") -> None:
    """Check x1 FP64 values at x0 are all finite. Returns x0=0 ok, x0=1 if any NaN/Inf."""
    asm.label(fn_label)
    asm.movz(3, 0x7FF)
    loop_lbl = f"{fn_label}_loop"
    bad_lbl = f"{fn_label}_bad"
    done_lbl = f"{fn_label}_done"
    asm.label(loop_lbl)
    asm.cbz(1, done_lbl)
    asm.ldr_d_post(0, 0, 8)
    asm.fmov_x_d(2, 0)
    asm.lsr_imm(2, 2, 52)
    asm.and_reg(2, 2, 3)
    asm.cmp(2, 3)
    asm.b_cond("eq", bad_lbl)
    asm.sub_imm(1, 1, 1)
    asm.b(loop_lbl)
    asm.label(bad_lbl)
    asm.movz(0, 1)
    asm.ret()
    asm.label(done_lbl)
    asm.movz(0, 0)
    asm.ret()


def _emit_dot_f64_neon(asm: Arm64Asm, fn_label: str = "_dot_f64_neon") -> None:
    """4-way unrolled 128-bit NEON FP64 dot product: x0=a, x1=b, x2=n -> d0=sum(a[i]*b[i])."""
    asm.label(fn_label)
    asm.eor_v16b(0, 0, 0)
    asm.eor_v16b(1, 1, 1)
    asm.eor_v16b(2, 2, 2)
    asm.eor_v16b(3, 3, 3)

    loop8 = f"{fn_label}_loop8"
    tail2 = f"{fn_label}_tail2"
    tail1 = f"{fn_label}_tail1"
    reduce_lbl = f"{fn_label}_reduce"

    asm.cmp_imm(2, 8)
    asm.b_cond("lo", tail2)
    asm.label(loop8)
    asm.ldp_q_post(4, 5, 0, 32)
    asm.ldp_q_post(6, 7, 1, 32)
    asm.fmla_2d(0, 4, 6)
    asm.fmla_2d(1, 5, 7)
    asm.ldp_q_post(4, 5, 0, 32)
    asm.ldp_q_post(6, 7, 1, 32)
    asm.fmla_2d(2, 4, 6)
    asm.fmla_2d(3, 5, 7)
    asm.sub_imm(2, 2, 8)
    asm.cmp_imm(2, 8)
    asm.b_cond("hs", loop8)

    asm.label(tail2)
    asm.cmp_imm(2, 2)
    asm.b_cond("lo", tail1)
    asm.ldr_q_post(4, 0, 16)
    asm.ldr_q_post(6, 1, 16)
    asm.fmla_2d(0, 4, 6)
    asm.sub_imm(2, 2, 2)
    asm.b(tail2)

    asm.label(tail1)
    asm.fadd_2d(0, 0, 1)
    asm.fadd_2d(2, 2, 3)
    asm.fadd_2d(0, 0, 2)
    asm.faddp_d(0, 0)
    asm.cbz(2, reduce_lbl)
    asm.ldr_d(4, 0, 0)
    asm.ldr_d(6, 1, 0)
    asm.fmadd_d(0, 4, 6, 0)
    asm.label(reduce_lbl)
    asm.ret()


def _emit_vmul_f64_neon(asm: Arm64Asm, fn_label: str = "_vmul_f64_neon") -> None:
    """NEON FP64 elementwise multiply: dst[i] = a[i] * b[i]. x0=dst, x1=a, x2=b, x3=n."""
    asm.label(fn_label)
    loop4 = f"{fn_label}_loop4"
    tail2 = f"{fn_label}_tail2"
    tail1 = f"{fn_label}_tail1"
    done = f"{fn_label}_done"

    asm.cmp_imm(3, 4)
    asm.b_cond("lo", tail2)
    asm.label(loop4)
    asm.ldp_q_post(0, 1, 1, 32)
    asm.ldp_q_post(2, 3, 2, 32)
    asm.fmul_2d(0, 0, 2)
    asm.fmul_2d(1, 1, 3)
    asm.stp_q_post(0, 1, 0, 32)
    asm.sub_imm(3, 3, 4)
    asm.cmp_imm(3, 4)
    asm.b_cond("hs", loop4)

    asm.label(tail2)
    asm.cmp_imm(3, 2)
    asm.b_cond("lo", tail1)
    asm.ldr_q_post(0, 1, 16)
    asm.ldr_q_post(2, 2, 16)
    asm.fmul_2d(0, 0, 2)
    asm.str_q_post(0, 0, 16)
    asm.sub_imm(3, 3, 2)
    asm.b(tail2)

    asm.label(tail1)
    asm.cbz(3, done)
    asm.ldr_d(0, 1, 0)
    asm.ldr_d(2, 2, 0)
    asm.fmul_d(0, 0, 2)
    asm.str_d(0, 0, 0)
    asm.label(done)
    asm.ret()


def _emit_axpy_f64_neon(asm: Arm64Asm, fn_label: str = "_axpy_f64_neon") -> None:
    """NEON FP64 AXPY (4-way unrolled = 8 doubles/iter): dst[i] += alpha * src[i]."""
    asm.label(fn_label)
    asm.dup_2d_elem0(4, 0)
    loop8 = f"{fn_label}_loop8"
    tail4 = f"{fn_label}_tail4"
    tail2 = f"{fn_label}_tail2"
    tail1 = f"{fn_label}_tail1"
    done = f"{fn_label}_done"

    asm.cmp_imm(2, 8)
    asm.b_cond("lo", tail4)
    asm.label(loop8)
    asm.ldp_q(0, 1, 0, 0)
    asm.ldp_q(5, 6, 0, 32)
    asm.ldp_q_post(2, 3, 1, 32)
    asm.fmla_2d(0, 2, 4)
    asm.fmla_2d(1, 3, 4)
    asm.ldp_q_post(2, 3, 1, 32)
    asm.fmla_2d(5, 2, 4)
    asm.fmla_2d(6, 3, 4)
    asm.stp_q(0, 1, 0, 0)
    asm.stp_q(5, 6, 0, 32)
    asm.add_imm(0, 0, 64)
    asm.sub_imm(2, 2, 8)
    asm.cmp_imm(2, 8)
    asm.b_cond("hs", loop8)

    asm.label(tail4)
    asm.cmp_imm(2, 4)
    asm.b_cond("lo", tail2)
    asm.ldp_q(0, 1, 0, 0)
    asm.ldp_q_post(2, 3, 1, 32)
    asm.fmla_2d(0, 2, 4)
    asm.fmla_2d(1, 3, 4)
    asm.stp_q_post(0, 1, 0, 32)
    asm.sub_imm(2, 2, 4)

    asm.label(tail2)
    asm.cmp_imm(2, 2)
    asm.b_cond("lo", tail1)
    asm.ldr_q(0, 0, 0)
    asm.ldr_q_post(2, 1, 16)
    asm.fmla_2d(0, 2, 4)
    asm.str_q_post(0, 0, 16)
    asm.sub_imm(2, 2, 2)

    asm.label(tail1)
    asm.cbz(2, done)
    asm.ldr_d(0, 0, 0)
    asm.ldr_d(2, 1, 0)
    asm.fmadd_d(0, 2, 4, 0)
    asm.str_d(0, 0, 0)
    asm.label(done)
    asm.ret()


def _emit_zero_f64_neon(asm: Arm64Asm, fn_label: str = "_zero_f64_neon") -> None:
    """Zero n FP64 elements at x0 (x1=n) using 128-bit NEON stores."""
    asm.label(fn_label)
    asm.eor_v16b(0, 0, 0)
    loop4 = f"{fn_label}_loop4"
    tail1 = f"{fn_label}_tail1"
    done = f"{fn_label}_done"
    asm.cmp_imm(1, 4)
    asm.b_cond("lo", tail1)
    asm.label(loop4)
    asm.stp_q_post(0, 0, 0, 32)
    asm.sub_imm(1, 1, 4)
    asm.cmp_imm(1, 4)
    asm.b_cond("hs", loop4)
    asm.label(tail1)
    asm.cbz(1, done)
    asm.str_d_post(0, 0, 8)
    asm.sub_imm(1, 1, 1)
    asm.b(tail1)
    asm.label(done)
    asm.ret()


def _emit_copy_f64_neon(asm: Arm64Asm, fn_label: str = "_copy_f64_neon") -> None:
    """Copy n FP64 elements from x1 (src) to x0 (dst), x2=n."""
    asm.label(fn_label)
    loop4 = f"{fn_label}_loop4"
    tail1 = f"{fn_label}_tail1"
    done = f"{fn_label}_done"
    asm.cmp_imm(2, 4)
    asm.b_cond("lo", tail1)
    asm.label(loop4)
    asm.ldp_q_post(0, 1, 1, 32)
    asm.stp_q_post(0, 1, 0, 32)
    asm.sub_imm(2, 2, 4)
    asm.cmp_imm(2, 4)
    asm.b_cond("hs", loop4)
    asm.label(tail1)
    asm.cbz(2, done)
    asm.ldr_d_post(0, 1, 8)
    asm.str_d_post(0, 0, 8)
    asm.sub_imm(2, 2, 1)
    asm.b(tail1)
    asm.label(done)
    asm.ret()


def _emit_solve_gepp(asm: Arm64Asm, fn_label: str = "_solve_gepp") -> None:
    """Gaussian Elimination with Partial Pivoting: solve A x = b in-place.

    Input:  x0 = A_ptr (n*n row-major f64), x1 = b_ptr (n f64), x2 = n
    Output: x0 = 0 on success (solution in b_ptr), x0 = 1 on singular/NaN pivot.
    """
    piv_eps_lbl = f"{fn_label}_piv_eps"
    asm.add_f64_const(piv_eps_lbl, 1e-14)

    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(20, 21, SP, -16)
    asm.stp_pre(22, 23, SP, -16)
    asm.stp_pre(24, 25, SP, -16)

    asm.mov(20, 0)  # x20 = A
    asm.mov(21, 1)  # x21 = b
    asm.mov(22, 2)  # x22 = n
    asm.ldr_d_lit(7, piv_eps_lbl)  # d7 = 1e-14 (relative scale factor)

    fail_lbl = f"{fn_label}_fail"

    # Scan A (n*n) and b (n) for non-finite values (NaN and +/-Inf) and compute max_a = max|A|
    asm.eor_v16b(6, 6, 6)  # d6 = max_a = 0.0
    asm.mul(10, 22, 22)    # x10 = n * n
    asm.movz(9, 0)
    sc_a = f"{fn_label}_sc_a"
    sc_a_done = f"{fn_label}_sc_a_done"
    asm.label(sc_a)
    asm.cmp(9, 10)
    asm.b_cond("hs", sc_a_done)
    asm.ldr_d_reg_lsl3(0, 20, 9)
    _emit_check_f64_finite_reg(asm, 0, 11, 12, 13, fail_lbl)
    asm.fabs_d(0, 0)
    asm.fmax_d(6, 6, 0)
    asm.add_imm(9, 9, 1)
    asm.b(sc_a)
    asm.label(sc_a_done)

    asm.movz(9, 0)
    sc_b = f"{fn_label}_sc_b"
    sc_b_done = f"{fn_label}_sc_b_done"
    asm.label(sc_b)
    asm.cmp(9, 22)
    asm.b_cond("hs", sc_b_done)
    asm.ldr_d_reg_lsl3(0, 21, 9)
    _emit_check_f64_finite_reg(asm, 0, 11, 12, 13, fail_lbl)
    asm.add_imm(9, 9, 1)
    asm.b(sc_b)
    asm.label(sc_b_done)

    # Require max_a > 0.0 and compute scale-aware threshold d7 = max_a * 1e-14
    asm.fcmp_d_zero(6)
    ma_ok = f"{fn_label}_ma_ok"
    asm.b_cond("gt", ma_ok)
    asm.b(fail_lbl)
    asm.label(ma_ok)
    asm.fmul_d(7, 6, 7)

    asm.movz(23, 0)
    k_loop = f"{fn_label}_k_loop"
    k_done = f"{fn_label}_k_done"

    asm.label(k_loop)
    asm.cmp(23, 22)
    asm.b_cond("hs", k_done)

    # Pivot search in column k (rejects BOTH NaN and +/-Inf)
    asm.mov(24, 23)
    asm.mul(9, 23, 22)
    asm.add(9, 9, 23)
    asm.ldr_d_reg_lsl3(0, 20, 9)
    _emit_check_f64_finite_reg(asm, 0, 11, 12, 13, fail_lbl)
    asm.fabs_d(0, 0)

    asm.add_imm(10, 23, 1)
    piv_loop = f"{fn_label}_piv_loop"
    piv_done = f"{fn_label}_piv_done"
    asm.label(piv_loop)
    asm.cmp(10, 22)
    asm.b_cond("hs", piv_done)
    asm.mul(11, 10, 22)
    asm.add(11, 11, 23)
    asm.ldr_d_reg_lsl3(1, 20, 11)
    _emit_check_f64_finite_reg(asm, 1, 12, 13, 14, fail_lbl)
    asm.fabs_d(1, 1)
    asm.fcmp_d(1, 0)
    piv_next = f"{fn_label}_piv_next"
    asm.b_cond("ls", piv_next)
    asm.fmov_d(0, 1)
    asm.mov(24, 10)
    asm.label(piv_next)
    asm.add_imm(10, 10, 1)
    asm.b(piv_loop)
    asm.label(piv_done)

    # Check finite |pivot| > scale-aware threshold (max_a * 1e-14)
    asm.fcmp_d(0, 7)
    piv_ok = f"{fn_label}_piv_ok"
    asm.b_cond("gt", piv_ok)
    asm.b(fail_lbl)
    asm.label(piv_ok)

    # Swap row k and best_row
    no_swap = f"{fn_label}_no_swap"
    asm.cmp(24, 23)
    asm.b_cond("eq", no_swap)
    asm.mul(9, 23, 22)
    asm.mul(10, 24, 22)
    asm.mov(11, 23)
    swap_loop = f"{fn_label}_swap_loop"
    swap_done = f"{fn_label}_swap_done"
    asm.label(swap_loop)
    asm.cmp(11, 22)
    asm.b_cond("hs", swap_done)
    asm.add(12, 9, 11)
    asm.add(13, 10, 11)
    asm.ldr_d_reg_lsl3(1, 20, 12)
    asm.ldr_d_reg_lsl3(2, 20, 13)
    asm.str_d_reg_lsl3(2, 20, 12)
    asm.str_d_reg_lsl3(1, 20, 13)
    asm.add_imm(11, 11, 1)
    asm.b(swap_loop)
    asm.label(swap_done)
    asm.ldr_d_reg_lsl3(1, 21, 23)
    asm.ldr_d_reg_lsl3(2, 21, 24)
    asm.str_d_reg_lsl3(2, 21, 23)
    asm.str_d_reg_lsl3(1, 21, 24)
    asm.label(no_swap)

    # Eliminate rows i = k+1 .. n-1 (with NEON .2d row update!)
    asm.mul(25, 23, 22)
    asm.add(9, 25, 23)
    asm.ldr_d_reg_lsl3(2, 20, 9)   # A[k, k]
    asm.ldr_d_reg_lsl3(3, 21, 23)  # b[k]

    asm.add_imm(10, 23, 1)
    elim_i = f"{fn_label}_elim_i"
    elim_i_done = f"{fn_label}_elim_i_done"
    asm.label(elim_i)
    asm.cmp(10, 22)
    asm.b_cond("hs", elim_i_done)
    asm.mul(11, 10, 22)
    asm.add(12, 11, 23)
    asm.ldr_d_reg_lsl3(4, 20, 12)
    asm.fdiv_d(4, 4, 2)  # factor
    _emit_check_f64_finite_reg(asm, 4, 12, 13, 14, fail_lbl)

    asm.ldr_d_reg_lsl3(5, 21, 10)
    asm.fmsub_d(5, 4, 3, 5)
    asm.str_d_reg_lsl3(5, 21, 10)

    # NEON .2d elimination across j = k+1 .. n-1
    asm.dup_2d_elem0(16, 4)
    asm.add_imm(13, 23, 1)
    asm.sub(14, 22, 13)  # rem = n - (k + 1)
    asm.add(15, 11, 13)
    asm.add(15, 20, 15, shift_lsl=3)  # ptr_i = &A[i, k+1]
    asm.add(16, 25, 13)
    asm.add(16, 20, 16, shift_lsl=3)  # ptr_k = &A[k, k+1]
    ej2 = f"{fn_label}_ej2"
    ej1 = f"{fn_label}_ej1"
    ejd = f"{fn_label}_ejd"
    asm.cmp_imm(14, 2)
    asm.b_cond("lo", ej1)
    asm.label(ej2)
    asm.ldr_q(5, 15, 0)
    asm.ldr_q_post(6, 16, 16)
    asm.fmls_2d(5, 6, 16)
    asm.str_q_post(5, 15, 16)
    asm.sub_imm(14, 14, 2)
    asm.cmp_imm(14, 2)
    asm.b_cond("hs", ej2)
    asm.label(ej1)
    asm.cbz(14, ejd)
    asm.ldr_d(5, 15, 0)
    asm.ldr_d(6, 16, 0)
    asm.fmsub_d(5, 4, 6, 5)
    asm.str_d(5, 15, 0)
    asm.label(ejd)

    asm.add_imm(10, 10, 1)
    asm.b(elim_i)
    asm.label(elim_i_done)

    asm.add_imm(23, 23, 1)
    asm.b(k_loop)
    asm.label(k_done)

    # Back-substitution
    asm.mov(23, 22)
    bs_loop = f"{fn_label}_bs_loop"
    bs_done = f"{fn_label}_bs_done"
    asm.label(bs_loop)
    asm.cbz(23, bs_done)
    asm.sub_imm(23, 23, 1)
    asm.mul(9, 23, 22)
    asm.ldr_d_reg_lsl3(0, 21, 23)
    asm.add_imm(10, 23, 1)
    bs_j = f"{fn_label}_bs_j"
    bs_j_done = f"{fn_label}_bs_j_done"
    asm.label(bs_j)
    asm.cmp(10, 22)
    asm.b_cond("hs", bs_j_done)
    asm.add(11, 9, 10)
    asm.ldr_d_reg_lsl3(1, 20, 11)
    asm.ldr_d_reg_lsl3(2, 21, 10)
    asm.fmsub_d(0, 1, 2, 0)
    asm.add_imm(10, 10, 1)
    asm.b(bs_j)
    asm.label(bs_j_done)
    asm.add(11, 9, 23)
    asm.ldr_d_reg_lsl3(1, 20, 11)
    asm.fdiv_d(0, 0, 1)
    _emit_check_f64_finite_reg(asm, 0, 12, 13, 14, fail_lbl)
    asm.str_d_reg_lsl3(0, 21, 23)
    asm.b(bs_loop)

    asm.label(bs_done)
    asm.movz(0, 0)
    ret_lbl = f"{fn_label}_ret"
    asm.b(ret_lbl)

    asm.label(fail_lbl)
    asm.movz(0, 1)
    asm.label(ret_lbl)
    asm.ldp_post(24, 25, SP, 16)
    asm.ldp_post(22, 23, SP, 16)
    asm.ldp_post(20, 21, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_eval_stage2_obj(asm: Arm64Asm, fn_label: str = "_eval_stage2_obj") -> None:
    """Fused 3-pass 128-bit NEON FP64 Stage 2 objective Q(theta) with centered cubic Markov projection.

    Pass 1 (Fused NEON .2d): omega, omega_lag, and sum(w_lag * omega_lag) in ONE streaming pass
      (fast paths for dim==1 OP/LP and dim==3 ACF, plus general fallback for any dim 1..6).
    Pass 2 (Fused NEON .2d): 10-accumulator Hankel cubic moments M1..M6 + R0..R3 + 4x4 GEPP.
    Pass 3 (Fused NEON .2d): Horner cubic + direct Q_OPLP / ACF moments Z'(w*xi) in ONE pass!
    """
    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(20, 21, SP, -16)
    asm.stp_pre(22, 23, SP, -16)
    asm.stp_pre(24, 25, SP, -16)
    asm.stp_pre(26, 27, SP, -16)

    asm.mov(20, 0)                      # x20 = theta_ptr
    asm.ldr(21, 19, CTX_CUR_N_LAG)      # x21 = cur_n_lag (compact active count!)
    asm.ldr(22, 19, CTX_METHOD)         # x22 = method
    asm.ldr(23, 19, CTX_CUR_DIM)        # x23 = dim
    asm.ldr(24, 19, CTX_N_LAG)          # x24 = col_stride (in doubles)
    asm.lsl_imm(24, 24, 3)              # x24 = col_stride_bytes = N_lag * 8

    # =========================================================================
    # PASS 1: Compute omega, omega_lag, and sum_wl = dot(w_lag, omega_lag)
    # =========================================================================
    p1_done = f"{fn_label}_p1_done"
    p1_try3 = f"{fn_label}_p1_try3"
    p1_gen = f"{fn_label}_p1_gen"

    # Fast path A: dim == 1 (OP/LP canonical)
    asm.cmp_imm(23, 1)
    asm.b_cond("ne", p1_try3)
    asm.movz(9, 0)
    p1d1_col_ok = f"{fn_label}_p1d1_col_ok"
    asm.cbnz(22, p1d1_col_ok)
    asm.ldr(9, 19, CTX_N_FREE)
    asm.label(p1d1_col_ok)
    asm.mul(9, 9, 24)  # col byte offset

    asm.ldr_d(0, 20, 0)
    asm.dup_2d_elem0(28, 0)        # v28 = b0
    asm.eor_v16b(16, 16, 16)       # v16 = sum_wl
    asm.ldr(0, 19, CTX_P_PHI_CUR)
    asm.ldr(1, 19, CTX_P_PHI_PREV)
    asm.ldr(2, 19, CTX_P_CUR_X_CUR)
    asm.add(2, 2, 9)
    asm.ldr(3, 19, CTX_P_CUR_X_PREV)
    asm.add(3, 3, 9)
    asm.ldr(4, 19, CTX_P_CUR_W_LAG)
    asm.ldr(5, 19, CTX_P_OMEGA)
    asm.ldr(6, 19, CTX_P_OMEGA_LAG)
    asm.mov(7, 21)

    p1d1_l2 = f"{fn_label}_p1d1_l2"
    p1d1_t1 = f"{fn_label}_p1d1_t1"
    asm.cmp_imm(7, 2)
    asm.b_cond("lo", p1d1_t1)
    asm.label(p1d1_l2)
    asm.ldr_q_post(0, 0, 16)
    asm.ldr_q_post(1, 2, 16)
    asm.fmls_2d(0, 1, 28)
    asm.str_q_post(0, 5, 16)
    asm.ldr_q_post(2, 1, 16)
    asm.ldr_q_post(3, 3, 16)
    asm.fmls_2d(2, 3, 28)
    asm.str_q_post(2, 6, 16)
    asm.ldr_q_post(4, 4, 16)
    asm.fmla_2d(16, 4, 2)
    asm.sub_imm(7, 7, 2)
    asm.cmp_imm(7, 2)
    asm.b_cond("hs", p1d1_l2)

    asm.label(p1d1_t1)
    asm.faddp_d(0, 16)
    asm.cbz(7, p1_done)
    asm.ldr_d(1, 0, 0)
    asm.ldr_d(2, 2, 0)
    asm.fmsub_d(1, 2, 28, 1)
    asm.str_d(1, 5, 0)
    asm.ldr_d(3, 1, 0)
    asm.ldr_d(4, 3, 0)
    asm.fmsub_d(3, 4, 28, 3)
    asm.str_d(3, 6, 0)
    asm.ldr_d(5, 4, 0)
    asm.fmadd_d(0, 5, 3, 0)
    asm.b(p1_done)

    # Fast path B: dim == 3 and method == 1 (ACF canonical 3-input)
    asm.label(p1_try3)
    asm.cmp_imm(23, 3)
    asm.b_cond("ne", p1_gen)
    asm.cbz(22, p1_gen)

    asm.ldr_d(0, 20, 0)
    asm.ldr_d(1, 20, 8)
    asm.ldr_d(2, 20, 16)
    asm.dup_2d_elem0(28, 0)  # v28 = b0
    asm.dup_2d_elem0(29, 1)  # v29 = b1
    asm.dup_2d_elem0(30, 2)  # v30 = b2
    asm.eor_v16b(16, 16, 16)  # v16 = sum_wl

    asm.ldr(0, 19, CTX_P_PHI_CUR)
    asm.ldr(1, 19, CTX_P_PHI_PREV)
    asm.ldr(2, 19, CTX_P_CUR_X_CUR)   # x0c
    asm.add(3, 2, 24)                  # x1c
    asm.add(4, 3, 24)                  # x2c
    asm.ldr(5, 19, CTX_P_CUR_X_PREV)   # x0p
    asm.add(6, 5, 24)                  # x1p
    asm.add(7, 6, 24)                  # x2p
    asm.ldr(9, 19, CTX_P_CUR_W_LAG)
    asm.ldr(10, 19, CTX_P_OMEGA)
    asm.ldr(11, 19, CTX_P_OMEGA_LAG)
    asm.mov(12, 21)

    p1d3_l2 = f"{fn_label}_p1d3_l2"
    p1d3_t1 = f"{fn_label}_p1d3_t1"
    asm.cmp_imm(12, 2)
    asm.b_cond("lo", p1d3_t1)
    asm.label(p1d3_l2)
    asm.ldr_q_post(0, 0, 16)   # phi_cur
    asm.ldr_q_post(1, 2, 16)   # x0c
    asm.ldr_q_post(2, 3, 16)   # x1c
    asm.ldr_q_post(3, 4, 16)   # x2c
    asm.fmls_2d(0, 1, 28)
    asm.fmls_2d(0, 2, 29)
    asm.fmls_2d(0, 3, 30)
    asm.str_q_post(0, 10, 16)
    asm.ldr_q_post(4, 1, 16)   # phi_prev
    asm.ldr_q_post(5, 5, 16)   # x0p
    asm.ldr_q_post(6, 6, 16)   # x1p
    asm.ldr_q_post(7, 7, 16)   # x2p
    asm.fmls_2d(4, 5, 28)
    asm.fmls_2d(4, 6, 29)
    asm.fmls_2d(4, 7, 30)
    asm.str_q_post(4, 11, 16)
    asm.ldr_q_post(17, 9, 16)  # w
    asm.fmla_2d(16, 17, 4)
    asm.sub_imm(12, 12, 2)
    asm.cmp_imm(12, 2)
    asm.b_cond("hs", p1d3_l2)

    asm.label(p1d3_t1)
    asm.faddp_d(0, 16)
    asm.cbz(12, p1_done)
    asm.ldr_d(1, 0, 0)
    asm.ldr_d(2, 2, 0)
    asm.fmsub_d(1, 2, 28, 1)
    asm.ldr_d(2, 3, 0)
    asm.fmsub_d(1, 2, 29, 1)
    asm.ldr_d(2, 4, 0)
    asm.fmsub_d(1, 2, 30, 1)
    asm.str_d(1, 10, 0)
    asm.ldr_d(3, 1, 0)
    asm.ldr_d(2, 5, 0)
    asm.fmsub_d(3, 2, 28, 3)
    asm.ldr_d(2, 6, 0)
    asm.fmsub_d(3, 2, 29, 3)
    asm.ldr_d(2, 7, 0)
    asm.fmsub_d(3, 2, 30, 3)
    asm.str_d(3, 11, 0)
    asm.ldr_d(4, 9, 0)
    asm.fmadd_d(0, 4, 3, 0)
    asm.b(p1_done)

    # General fallback for any other dim in 1..6
    asm.label(p1_gen)
    asm.ldr(0, 19, CTX_P_OMEGA)
    asm.ldr(1, 19, CTX_P_PHI_CUR)
    asm.mov(2, 21)
    asm.bl("_copy_f64_neon")
    asm.ldr(0, 19, CTX_P_OMEGA_LAG)
    asm.ldr(1, 19, CTX_P_PHI_PREV)
    asm.mov(2, 21)
    asm.bl("_copy_f64_neon")

    asm.movz(27, 0)
    col_off_done = f"{fn_label}_col_off_done"
    asm.cbnz(22, col_off_done)
    asm.ldr(27, 19, CTX_N_FREE)
    asm.label(col_off_done)

    asm.movz(25, 0)
    sub_loop = f"{fn_label}_sub_loop"
    sub_done = f"{fn_label}_sub_done"
    asm.label(sub_loop)
    asm.cmp(25, 23)
    asm.b_cond("hs", sub_done)
    asm.add(9, 27, 25)
    asm.mul(26, 9, 24)
    asm.ldr_d_reg_lsl3(0, 20, 25)
    asm.fneg_d(0, 0)
    asm.ldr(0, 19, CTX_P_OMEGA)
    asm.ldr(1, 19, CTX_P_CUR_X_CUR)
    asm.add(1, 1, 26)
    asm.mov(2, 21)
    asm.bl("_axpy_f64_neon")
    asm.ldr_d_reg_lsl3(0, 20, 25)
    asm.fneg_d(0, 0)
    asm.ldr(0, 19, CTX_P_OMEGA_LAG)
    asm.ldr(1, 19, CTX_P_CUR_X_PREV)
    asm.add(1, 1, 26)
    asm.mov(2, 21)
    asm.bl("_axpy_f64_neon")
    asm.add_imm(25, 25, 1)
    asm.b(sub_loop)
    asm.label(sub_done)
    asm.ldr(0, 19, CTX_P_CUR_W_LAG)
    asm.ldr(1, 19, CTX_P_OMEGA_LAG)
    asm.mov(2, 21)
    asm.bl("_dot_f64_neon")

    # d0 = sum_wl -> d27 = mu_wl = sum_wl / w_tot
    asm.label(p1_done)
    asm.ldr_d(1, 19, CTX_W_TOT)
    asm.fdiv_d(27, 0, 1)

    # =========================================================================
    # PASS 2: Fused 128-bit NEON .2d Hankel cubic moments M1..M6 and R0..R3
    # =========================================================================
    asm.dup_2d_elem0(26, 27)
    for vr in range(16, 26):
        asm.eor_v16b(vr, vr, vr)

    asm.ldr(9, 19, CTX_P_CUR_W_LAG)
    asm.ldr(10, 19, CTX_P_OMEGA_LAG)
    asm.ldr(11, 19, CTX_P_OMEGA)
    asm.mov(12, 21)

    h_loop2 = f"{fn_label}_h_loop2"
    h_tail1 = f"{fn_label}_h_tail1"
    h_reduce = f"{fn_label}_h_reduce"

    asm.cmp_imm(12, 2)
    asm.b_cond("lo", h_tail1)
    asm.label(h_loop2)
    asm.ldr_q_post(0, 9, 16)
    asm.ldr_q_post(1, 10, 16)
    asm.ldr_q_post(2, 11, 16)
    asm.fsub_2d(1, 1, 26)       # u
    asm.fmul_2d(2, 2, 0)        # wo
    asm.fmla_2d(16, 0, 1)       # M1
    asm.fadd_2d(22, 22, 2)      # R0
    asm.fmla_2d(23, 2, 1)       # R1
    asm.fmul_2d(3, 1, 1)        # u2
    asm.fmla_2d(17, 0, 3)       # M2
    asm.fmla_2d(24, 2, 3)       # R2
    asm.fmul_2d(4, 3, 1)        # u3
    asm.fmla_2d(18, 0, 4)       # M3
    asm.fmla_2d(25, 2, 4)       # R3
    asm.fmul_2d(5, 3, 3)        # u4
    asm.fmla_2d(19, 0, 5)       # M4
    asm.fmul_2d(6, 5, 1)        # u5
    asm.fmla_2d(20, 0, 6)       # M5
    asm.fmul_2d(7, 4, 4)        # u6
    asm.fmla_2d(21, 0, 7)       # M6
    asm.sub_imm(12, 12, 2)
    asm.cmp_imm(12, 2)
    asm.b_cond("hs", h_loop2)

    asm.label(h_tail1)
    for vr in range(16, 26):
        asm.faddp_d(vr, vr)

    asm.cbz(12, h_reduce)
    asm.ldr_d(0, 9, 0)
    asm.ldr_d(1, 10, 0)
    asm.ldr_d(2, 11, 0)
    asm.fsub_d(1, 1, 27)
    asm.fmul_d(2, 2, 0)
    asm.fmadd_d(16, 0, 1, 16)
    asm.fadd_d(22, 22, 2)
    asm.fmadd_d(23, 2, 1, 23)
    asm.fmul_d(3, 1, 1)
    asm.fmadd_d(17, 0, 3, 17)
    asm.fmadd_d(24, 2, 3, 24)
    asm.fmul_d(4, 3, 1)
    asm.fmadd_d(18, 0, 4, 18)
    asm.fmadd_d(25, 2, 4, 25)
    asm.fmul_d(5, 3, 3)
    asm.fmadd_d(19, 0, 5, 19)
    asm.fmul_d(6, 5, 1)
    asm.fmadd_d(20, 0, 6, 20)
    asm.fmul_d(7, 4, 4)
    asm.fmadd_d(21, 0, 7, 21)

    asm.label(h_reduce)
    asm.ldr(13, 19, CTX_P_MAT4)
    asm.str_d(27, 13, 160)        # save mu_wl
    asm.ldr_d(28, 19, CTX_W_TOT)  # M0
    asm.str_d(28, 13, 0)
    asm.str_d(16, 13, 8)
    asm.str_d(17, 13, 16)
    asm.str_d(18, 13, 24)
    asm.str_d(16, 13, 32)
    asm.str_d(17, 13, 40)
    asm.str_d(18, 13, 48)
    asm.str_d(19, 13, 56)
    asm.str_d(17, 13, 64)
    asm.str_d(18, 13, 72)
    asm.str_d(19, 13, 80)
    asm.str_d(20, 13, 88)
    asm.str_d(18, 13, 96)
    asm.str_d(19, 13, 104)
    asm.str_d(20, 13, 112)
    asm.str_d(21, 13, 120)
    asm.str_d(22, 13, 128)
    asm.str_d(23, 13, 136)
    asm.str_d(24, 13, 144)
    asm.str_d(25, 13, 152)

    asm.mov(0, 13)
    asm.add_imm(1, 13, 128)
    asm.movz(2, 4)
    asm.bl("_solve_gepp")
    err_lbl = f"{fn_label}_err"
    asm.cbnz(0, err_lbl)

    asm.ldr(13, 19, CTX_P_MAT4)
    asm.ldr_d(16, 13, 160)  # mu_wl
    asm.ldr_d(17, 13, 128)  # c0
    asm.ldr_d(18, 13, 136)  # c1
    asm.ldr_d(19, 13, 144)  # c2
    asm.ldr_d(20, 13, 152)  # c3
    asm.str_d(17, 19, CTX_MARKOV_C + 0)
    asm.str_d(18, 19, CTX_MARKOV_C + 8)
    asm.str_d(19, 19, CTX_MARKOV_C + 16)
    asm.str_d(20, 19, CTX_MARKOV_C + 24)
    asm.dup_2d_elem0(21, 16)  # v21 = mu_wl
    asm.dup_2d_elem0(22, 17)  # v22 = c0
    asm.dup_2d_elem0(23, 18)  # v23 = c1
    asm.dup_2d_elem0(24, 19)  # v24 = c2
    asm.dup_2d_elem0(25, 20)  # v25 = c3

    # =========================================================================
    # PASS 3: Fused Horner + Objective Accumulation
    # =========================================================================
    acf_path = f"{fn_label}_acf"
    ret_lbl = f"{fn_label}_ret"
    asm.cbnz(22, acf_path)

    # --- OP/LP Fused Pass 3 (fast path for dim==1: zero extra copy/axpy!) ---
    oplp_gen = f"{fn_label}_oplp_gen"
    oplp_done = f"{fn_label}_oplp_done"
    asm.cmp_imm(23, 1)
    asm.b_cond("ne", oplp_gen)

    asm.ldr_d(0, 20, 0)
    asm.dup_2d_elem0(28, 0)  # v28 = b0
    asm.ldr(9, 19, CTX_N_FREE)
    asm.mul(9, 9, 24)
    asm.ldr(10, 19, CTX_P_CUR_X_CUR)
    asm.add(10, 10, 9)               # x10 = x0_cur
    asm.ldr(9, 19, CTX_P_CUR_W_LAG)  # x9 = w
    asm.ldr(11, 19, CTX_P_OMEGA_LAG) # x11 = omega_lag
    asm.ldr(12, 19, CTX_P_Y_CLEAN_CUR)  # x12 = y_clean_cur
    asm.mov(13, 21)                  # rem
    asm.eor_v16b(0, 0, 0)            # v0 = acc

    op1_l2 = f"{fn_label}_op1_l2"
    op1_t1 = f"{fn_label}_op1_t1"
    asm.cmp_imm(13, 2)
    asm.b_cond("lo", op1_t1)
    asm.label(op1_l2)
    asm.ldr_q_post(1, 9, 16)    # w
    asm.ldr_q_post(2, 11, 16)   # omega_lag
    asm.ldr_q_post(3, 12, 16)   # y_clean_cur
    asm.ldr_q_post(7, 10, 16)   # x0_cur
    asm.fmls_2d(3, 7, 28)       # target = y_clean_cur - b0 * x0_cur
    asm.fsub_2d(2, 2, 21)       # u
    asm.orr_v16b(4, 24, 24)
    asm.fmla_2d(4, 25, 2)
    asm.orr_v16b(5, 23, 23)
    asm.fmla_2d(5, 4, 2)
    asm.orr_v16b(6, 22, 22)
    asm.fmla_2d(6, 5, 2)        # g
    asm.fsub_2d(3, 3, 6)        # xi
    asm.fmul_2d(4, 1, 3)        # w * xi
    asm.fmla_2d(0, 4, 3)        # acc += w * xi^2
    asm.sub_imm(13, 13, 2)
    asm.cmp_imm(13, 2)
    asm.b_cond("hs", op1_l2)

    asm.label(op1_t1)
    asm.faddp_d(0, 0)
    asm.cbz(13, oplp_done)
    asm.ldr_d(1, 9, 0)
    asm.ldr_d(2, 11, 0)
    asm.ldr_d(3, 12, 0)
    asm.ldr_d(7, 10, 0)
    asm.fmsub_d(3, 7, 28, 3)
    asm.fsub_d(2, 2, 16)
    asm.fmadd_d(4, 20, 2, 19)
    asm.fmadd_d(4, 4, 2, 18)
    asm.fmadd_d(4, 4, 2, 17)
    asm.fsub_d(3, 3, 4)
    asm.fmul_d(4, 1, 3)
    asm.fmadd_d(0, 4, 3, 0)
    asm.b(oplp_done)

    # OP/LP general dim > 1 fallback
    asm.label(oplp_gen)
    asm.ldr(0, 19, CTX_P_OMEGA)
    asm.ldr(1, 19, CTX_P_Y_CLEAN_CUR)
    asm.mov(2, 21)
    asm.bl("_copy_f64_neon")
    asm.ldr(27, 19, CTX_N_FREE)
    asm.movz(25, 0)
    oplp_sub = f"{fn_label}_oplp_sub"
    oplp_sub_done = f"{fn_label}_oplp_sub_done"
    asm.label(oplp_sub)
    asm.cmp(25, 23)
    asm.b_cond("hs", oplp_sub_done)
    asm.ldr_d_reg_lsl3(0, 20, 25)
    asm.fneg_d(0, 0)
    asm.add(9, 27, 25)
    asm.mul(9, 9, 24)
    asm.ldr(0, 19, CTX_P_OMEGA)
    asm.ldr(1, 19, CTX_P_CUR_X_CUR)
    asm.add(1, 1, 9)
    asm.mov(2, 21)
    asm.bl("_axpy_f64_neon")
    asm.add_imm(25, 25, 1)
    asm.b(oplp_sub)
    asm.label(oplp_sub_done)

    asm.ldr(13, 19, CTX_P_MAT4)
    asm.ldr_d(16, 13, 160)
    asm.ldr_d(17, 19, CTX_MARKOV_C + 0)
    asm.ldr_d(18, 19, CTX_MARKOV_C + 8)
    asm.ldr_d(19, 19, CTX_MARKOV_C + 16)
    asm.ldr_d(20, 19, CTX_MARKOV_C + 24)
    asm.dup_2d_elem0(21, 16)
    asm.dup_2d_elem0(22, 17)
    asm.dup_2d_elem0(23, 18)
    asm.dup_2d_elem0(24, 19)
    asm.dup_2d_elem0(25, 20)
    asm.eor_v16b(0, 0, 0)
    asm.ldr(9, 19, CTX_P_CUR_W_LAG)
    asm.ldr(10, 19, CTX_P_OMEGA_LAG)
    asm.ldr(11, 19, CTX_P_OMEGA)
    asm.mov(12, 21)
    opg_l2 = f"{fn_label}_opg_l2"
    opg_t1 = f"{fn_label}_opg_t1"
    asm.cmp_imm(12, 2)
    asm.b_cond("lo", opg_t1)
    asm.label(opg_l2)
    asm.ldr_q_post(1, 9, 16)
    asm.ldr_q_post(2, 10, 16)
    asm.ldr_q_post(3, 11, 16)
    asm.fsub_2d(2, 2, 21)
    asm.orr_v16b(4, 24, 24)
    asm.fmla_2d(4, 25, 2)
    asm.orr_v16b(5, 23, 23)
    asm.fmla_2d(5, 4, 2)
    asm.orr_v16b(6, 22, 22)
    asm.fmla_2d(6, 5, 2)
    asm.fsub_2d(3, 3, 6)
    asm.fmul_2d(4, 1, 3)
    asm.fmla_2d(0, 4, 3)
    asm.sub_imm(12, 12, 2)
    asm.cmp_imm(12, 2)
    asm.b_cond("hs", opg_l2)
    asm.label(opg_t1)
    asm.faddp_d(0, 0)
    asm.cbz(12, oplp_done)
    asm.ldr_d(1, 9, 0)
    asm.ldr_d(2, 10, 0)
    asm.ldr_d(3, 11, 0)
    asm.fsub_d(2, 2, 16)
    asm.fmadd_d(4, 20, 2, 19)
    asm.fmadd_d(4, 4, 2, 18)
    asm.fmadd_d(4, 4, 2, 17)
    asm.fsub_d(3, 3, 4)
    asm.fmul_d(4, 1, 3)
    asm.fmadd_d(0, 4, 3, 0)

    asm.label(oplp_done)
    _emit_check_f64_finite_reg(asm, 0, 9, 10, 11, err_lbl)
    asm.str_d(0, 19, CTX_CUR_Q_OBJ)
    asm.movz(0, 0)
    asm.b(ret_lbl)

    # --- ACF Fused Pass 3 (fast path dim==3: compute Horner + Z'(w*xi) in ONE pass!) ---
    asm.label(acf_path)
    asm.ldr(26, 19, CTX_P_MATD)
    asm.add_imm(26, 26, 384)  # x26 = mom_ptr
    acf_gen = f"{fn_label}_acf_gen"
    acf_quad = f"{fn_label}_acf_quad"
    asm.cmp_imm(23, 3)
    asm.b_cond("ne", acf_gen)

    asm.eor_v16b(28, 28, 28)  # mom[0]
    asm.eor_v16b(29, 29, 29)  # mom[1]
    asm.eor_v16b(30, 30, 30)  # mom[2]

    asm.ldr(0, 19, CTX_P_CUR_W_LAG)
    asm.ldr(1, 19, CTX_P_OMEGA_LAG)
    asm.ldr(2, 19, CTX_P_OMEGA)
    asm.ldr(3, 19, CTX_P_CUR_Z)   # z0
    asm.add(4, 3, 24)             # z1
    asm.add(5, 4, 24)             # z2
    asm.mov(6, 21)                # rem

    acf3_l2 = f"{fn_label}_acf3_l2"
    acf3_t1 = f"{fn_label}_acf3_t1"
    acf3_st = f"{fn_label}_acf3_st"
    asm.cmp_imm(6, 2)
    asm.b_cond("lo", acf3_t1)
    asm.label(acf3_l2)
    asm.ldr_q_post(0, 0, 16)   # w
    asm.ldr_q_post(1, 1, 16)   # omega_lag
    asm.ldr_q_post(2, 2, 16)   # omega
    asm.fsub_2d(1, 1, 21)      # u
    asm.orr_v16b(3, 24, 24)
    asm.fmla_2d(3, 25, 1)
    asm.orr_v16b(4, 23, 23)
    asm.fmla_2d(4, 3, 1)
    asm.orr_v16b(5, 22, 22)
    asm.fmla_2d(5, 4, 1)       # g
    asm.fsub_2d(2, 2, 5)       # xi
    asm.fmul_2d(2, 0, 2)       # w_xi
    asm.ldr_q_post(6, 3, 16)   # z0
    asm.ldr_q_post(7, 4, 16)   # z1
    asm.ldr_q_post(26, 5, 16)  # z2
    asm.fmla_2d(28, 2, 6)
    asm.fmla_2d(29, 2, 7)
    asm.fmla_2d(30, 2, 26)
    asm.sub_imm(6, 6, 2)
    asm.cmp_imm(6, 2)
    asm.b_cond("hs", acf3_l2)

    asm.label(acf3_t1)
    asm.faddp_d(28, 28)
    asm.faddp_d(29, 29)
    asm.faddp_d(30, 30)
    asm.cbz(6, acf3_st)
    asm.ldr_d(0, 0, 0)
    asm.ldr_d(1, 1, 0)
    asm.ldr_d(2, 2, 0)
    asm.fsub_d(1, 1, 16)
    asm.fmadd_d(3, 20, 1, 19)
    asm.fmadd_d(3, 3, 1, 18)
    asm.fmadd_d(3, 3, 1, 17)
    asm.fsub_d(2, 2, 3)
    asm.fmul_d(2, 0, 2)
    asm.ldr_d(6, 3, 0)
    asm.ldr_d(7, 4, 0)
    asm.ldr_d(26, 5, 0)
    asm.fmadd_d(28, 2, 6, 28)
    asm.fmadd_d(29, 2, 7, 29)
    asm.fmadd_d(30, 2, 26, 30)

    asm.label(acf3_st)
    asm.str_d(28, 26, 0)
    asm.str_d(29, 26, 8)
    asm.str_d(30, 26, 16)
    asm.b(acf_quad)

    # ACF general dim != 3 fallback
    asm.label(acf_gen)
    asm.ldr(9, 19, CTX_P_CUR_W_LAG)
    asm.ldr(10, 19, CTX_P_OMEGA_LAG)
    asm.ldr(11, 19, CTX_P_OMEGA)
    asm.mov(12, 21)
    acfg_l2 = f"{fn_label}_acfg_l2"
    acfg_t1 = f"{fn_label}_acfg_t1"
    acfg_m = f"{fn_label}_acfg_m"
    asm.cmp_imm(12, 2)
    asm.b_cond("lo", acfg_t1)
    asm.label(acfg_l2)
    asm.ldr_q_post(1, 9, 16)
    asm.ldr_q_post(2, 10, 16)
    asm.ldr_q(3, 11, 0)
    asm.fsub_2d(2, 2, 21)
    asm.orr_v16b(4, 24, 24)
    asm.fmla_2d(4, 25, 2)
    asm.orr_v16b(5, 23, 23)
    asm.fmla_2d(5, 4, 2)
    asm.orr_v16b(6, 22, 22)
    asm.fmla_2d(6, 5, 2)
    asm.fsub_2d(3, 3, 6)
    asm.fmul_2d(3, 1, 3)
    asm.str_q_post(3, 11, 16)
    asm.sub_imm(12, 12, 2)
    asm.cmp_imm(12, 2)
    asm.b_cond("hs", acfg_l2)
    asm.label(acfg_t1)
    asm.cbz(12, acfg_m)
    asm.ldr_d(1, 9, 0)
    asm.ldr_d(2, 10, 0)
    asm.ldr_d(3, 11, 0)
    asm.fsub_d(2, 2, 16)
    asm.fmadd_d(4, 20, 2, 19)
    asm.fmadd_d(4, 4, 2, 18)
    asm.fmadd_d(4, 4, 2, 17)
    asm.fsub_d(3, 3, 4)
    asm.fmul_d(3, 1, 3)
    asm.str_d(3, 11, 0)
    asm.label(acfg_m)
    asm.movz(25, 0)
    mom_loop = f"{fn_label}_mom_loop"
    asm.label(mom_loop)
    asm.cmp(25, 23)
    asm.b_cond("hs", acf_quad)
    asm.mul(9, 25, 24)
    asm.ldr(0, 19, CTX_P_CUR_Z)
    asm.add(0, 0, 9)
    asm.ldr(1, 19, CTX_P_OMEGA)
    asm.mov(2, 21)
    asm.bl("_dot_f64_neon")
    asm.str_d_reg_lsl3(0, 26, 25)
    asm.add_imm(25, 25, 1)
    asm.b(mom_loop)

    # Quadratic form Q = mom' W_acf mom
    asm.label(acf_quad)
    asm.ldr(27, 19, CTX_P_W_ACF)
    asm.eor_v16b(0, 0, 0)
    asm.movz(9, 0)
    q_a = f"{fn_label}_q_a"
    q_a_done = f"{fn_label}_q_a_done"
    asm.label(q_a)
    asm.cmp(9, 23)
    asm.b_cond("hs", q_a_done)
    asm.ldr_d_reg_lsl3(1, 26, 9)
    asm.eor_v16b(2, 2, 2)
    asm.mul(10, 9, 23)
    asm.movz(11, 0)
    q_b = f"{fn_label}_q_b"
    q_b_done = f"{fn_label}_q_b_done"
    asm.label(q_b)
    asm.cmp(11, 23)
    asm.b_cond("hs", q_b_done)
    asm.add(12, 10, 11)
    asm.ldr_d_reg_lsl3(3, 27, 12)
    asm.ldr_d_reg_lsl3(4, 26, 11)
    asm.fmadd_d(2, 3, 4, 2)
    asm.add_imm(11, 11, 1)
    asm.b(q_b)
    asm.label(q_b_done)
    asm.fmadd_d(0, 1, 2, 0)
    asm.add_imm(9, 9, 1)
    asm.b(q_a)
    asm.label(q_a_done)

    _emit_check_f64_finite_reg(asm, 0, 9, 10, 11, err_lbl)
    asm.str_d(0, 19, CTX_CUR_Q_OBJ)
    asm.movz(0, 0)
    asm.b(ret_lbl)

    asm.label(err_lbl)
    asm.movz(0, 1)
    asm.label(ret_lbl)
    asm.ldp_post(26, 27, SP, 16)
    asm.ldp_post(24, 25, SP, 16)
    asm.ldp_post(22, 23, SP, 16)
    asm.ldp_post(20, 21, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_nelder_mead(asm: Arm64Asm, fn_label: str = "_nelder_mead") -> None:
    """Deterministic Nelder-Mead simplex minimizing `_eval_stage2_obj`.

    Uses NaN-propagating FMAX + ordered b.ls / b.mi (ZERO fmaxnm or unordered b.lt/b.le!).
    """
    one_lbl = f"{fn_label}_one"
    two_lbl = f"{fn_label}_two"
    half_lbl = f"{fn_label}_half"
    asm.add_f64_const(one_lbl, 1.0)
    asm.add_f64_const(two_lbl, 2.0)
    asm.add_f64_const(half_lbl, 0.5)

    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(20, 21, SP, -16)
    asm.stp_pre(22, 23, SP, -16)
    asm.stp_pre(24, 25, SP, -16)
    asm.stp_pre(26, 27, SP, -16)

    asm.mov(20, 0)
    asm.ldr(21, 19, CTX_CUR_DIM)
    asm.ldr(22, 19, CTX_P_SIMPLEX)
    asm.ldr(23, 19, CTX_P_FVALS)
    asm.ldr(24, 19, CTX_P_NM_WORK)
    asm.add_imm(25, 21, 1)

    err_lbl = f"{fn_label}_err"
    ret_lbl = f"{fn_label}_ret"

    # Initial simplex
    asm.movz(9, 0)
    init_v0 = f"{fn_label}_init_v0"
    init_v0_done = f"{fn_label}_init_v0_done"
    asm.label(init_v0)
    asm.cmp(9, 21)
    asm.b_cond("hs", init_v0_done)
    asm.ldr_d_reg_lsl3(0, 20, 9)
    asm.str_d_reg_lsl3(0, 22, 9)
    asm.add_imm(9, 9, 1)
    asm.b(init_v0)
    asm.label(init_v0_done)

    asm.mov(0, 22)
    asm.bl("_eval_stage2_obj")
    asm.cbnz(0, err_lbl)
    asm.str_d(0, 23, 0)

    asm.movz(26, 0)
    init_vj = f"{fn_label}_init_vj"
    init_vj_done = f"{fn_label}_init_vj_done"
    asm.label(init_vj)
    asm.cmp(26, 21)
    asm.b_cond("hs", init_vj_done)
    asm.add_imm(10, 26, 1)
    asm.mul(10, 10, 21)
    asm.movz(11, 0)
    copy_vj = f"{fn_label}_copy_vj"
    copy_vj_done = f"{fn_label}_copy_vj_done"
    asm.label(copy_vj)
    asm.cmp(11, 21)
    asm.b_cond("hs", copy_vj_done)
    asm.ldr_d_reg_lsl3(0, 20, 11)
    asm.cmp(11, 26)
    no_step = f"{fn_label}_no_step"
    asm.b_cond("ne", no_step)
    asm.ldr_d(1, 19, CTX_STEP)
    asm.fadd_d(0, 0, 1)
    asm.label(no_step)
    asm.add(12, 10, 11)
    asm.str_d_reg_lsl3(0, 22, 12)
    asm.add_imm(11, 11, 1)
    asm.b(copy_vj)
    asm.label(copy_vj_done)

    asm.lsl_imm(10, 10, 3)
    asm.add(0, 22, 10)
    asm.bl("_eval_stage2_obj")
    asm.cbnz(0, err_lbl)
    asm.add_imm(10, 26, 1)
    asm.str_d_reg_lsl3(0, 23, 10)

    asm.add_imm(26, 26, 1)
    asm.b(init_vj)
    asm.label(init_vj_done)

    # Main Nelder-Mead loop
    asm.movz(26, 0)
    iter_loop = f"{fn_label}_iter_loop"
    conv_lbl = f"{fn_label}_converged"

    asm.label(iter_loop)
    asm.movz(9, 1)
    sort_i = f"{fn_label}_sort_i"
    sort_done = f"{fn_label}_sort_done"
    asm.label(sort_i)
    asm.cmp(9, 25)
    asm.b_cond("hs", sort_done)
    asm.mov(10, 9)
    sort_k = f"{fn_label}_sort_k"
    sort_k_done = f"{fn_label}_sort_k_done"
    asm.label(sort_k)
    asm.cbz(10, sort_k_done)
    asm.sub_imm(11, 10, 1)
    asm.ldr_d_reg_lsl3(0, 23, 10)
    asm.ldr_d_reg_lsl3(1, 23, 11)
    asm.fcmp_d(0, 1)
    asm.b_cond("vs", err_lbl)
    asm.b_cond("ge", sort_k_done)
    asm.str_d_reg_lsl3(1, 23, 10)
    asm.str_d_reg_lsl3(0, 23, 11)
    asm.mul(12, 10, 21)
    asm.mul(13, 11, 21)
    asm.movz(14, 0)
    sw_v = f"{fn_label}_sw_v"
    sw_v_done = f"{fn_label}_sw_v_done"
    asm.label(sw_v)
    asm.cmp(14, 21)
    asm.b_cond("hs", sw_v_done)
    asm.add(15, 12, 14)
    asm.add(16, 13, 14)
    asm.ldr_d_reg_lsl3(0, 22, 15)
    asm.ldr_d_reg_lsl3(1, 22, 16)
    asm.str_d_reg_lsl3(1, 22, 15)
    asm.str_d_reg_lsl3(0, 22, 16)
    asm.add_imm(14, 14, 1)
    asm.b(sw_v)
    asm.label(sw_v_done)
    asm.mov(10, 11)
    asm.b(sort_k)
    asm.label(sort_k_done)
    asm.add_imm(9, 9, 1)
    asm.b(sort_i)
    asm.label(sort_done)

    # NaN-propagating FMAX convergence check
    asm.eor_v16b(0, 0, 0)
    asm.eor_v16b(1, 1, 1)
    asm.ldr_d(2, 23, 0)
    asm.movz(9, 1)
    span_i = f"{fn_label}_span_i"
    span_done = f"{fn_label}_span_done"
    asm.label(span_i)
    asm.cmp(9, 25)
    asm.b_cond("hs", span_done)
    asm.ldr_d_reg_lsl3(3, 23, 9)
    asm.fsub_d(3, 3, 2)
    asm.fabs_d(3, 3)
    asm.fmax_d(0, 0, 3)
    asm.mul(10, 9, 21)
    asm.movz(11, 0)
    span_j = f"{fn_label}_span_j"
    span_j_done = f"{fn_label}_span_j_done"
    asm.label(span_j)
    asm.cmp(11, 21)
    asm.b_cond("hs", span_j_done)
    asm.add(12, 10, 11)
    asm.ldr_d_reg_lsl3(4, 22, 12)
    asm.ldr_d_reg_lsl3(5, 22, 11)
    asm.fsub_d(4, 4, 5)
    asm.fabs_d(4, 4)
    asm.fmax_d(1, 1, 4)
    asm.add_imm(11, 11, 1)
    asm.b(span_j)
    asm.label(span_j_done)
    asm.add_imm(9, 9, 1)
    asm.b(span_i)
    asm.label(span_done)

    asm.fabs_d(3, 2)
    asm.ldr_d_lit(4, one_lbl)
    asm.fadd_d(3, 3, 4)
    asm.ldr_d(4, 19, CTX_FTOL)
    asm.fmul_d(3, 3, 4)
    asm.fcmp_d(0, 3)
    asm.b_cond("vs", err_lbl)
    not_conv_lbl = f"{fn_label}_not_conv"
    asm.b_cond("gt", not_conv_lbl)
    asm.ldr_d(4, 19, CTX_XTOL)
    asm.fcmp_d(1, 4)
    asm.b_cond("vs", err_lbl)
    asm.b_cond("ls", conv_lbl)

    asm.label(not_conv_lbl)
    asm.ldr(9, 19, CTX_MAX_ITER)
    asm.cmp(26, 9)
    asm.b_cond("hs", err_lbl)

    # Centroid
    asm.scvtf_d_x(6, 21)
    asm.movz(9, 0)
    cent_j = f"{fn_label}_cent_j"
    cent_j_done = f"{fn_label}_cent_j_done"
    asm.label(cent_j)
    asm.cmp(9, 21)
    asm.b_cond("hs", cent_j_done)
    asm.eor_v16b(0, 0, 0)
    asm.movz(10, 0)
    cent_i = f"{fn_label}_cent_i"
    cent_i_done = f"{fn_label}_cent_i_done"
    asm.label(cent_i)
    asm.cmp(10, 21)
    asm.b_cond("hs", cent_i_done)
    asm.mul(11, 10, 21)
    asm.add(11, 11, 9)
    asm.ldr_d_reg_lsl3(1, 22, 11)
    asm.fadd_d(0, 0, 1)
    asm.add_imm(10, 10, 1)
    asm.b(cent_i)
    asm.label(cent_i_done)
    asm.fdiv_d(0, 0, 6)
    asm.str_d_reg_lsl3(0, 24, 9)
    asm.add_imm(9, 9, 1)
    asm.b(cent_j)
    asm.label(cent_j_done)

    asm.mul(27, 21, 21)

    # Reflection
    asm.movz(9, 0)
    refl_j = f"{fn_label}_refl_j"
    refl_j_done = f"{fn_label}_refl_j_done"
    asm.label(refl_j)
    asm.cmp(9, 21)
    asm.b_cond("hs", refl_j_done)
    asm.ldr_d_reg_lsl3(0, 24, 9)
    asm.add(10, 27, 9)
    asm.ldr_d_reg_lsl3(1, 22, 10)
    asm.fsub_d(2, 0, 1)
    asm.fadd_d(2, 0, 2)
    asm.add(11, 21, 9)
    asm.str_d_reg_lsl3(2, 24, 11)
    asm.add_imm(9, 9, 1)
    asm.b(refl_j)
    asm.label(refl_j_done)

    asm.lsl_imm(9, 21, 3)
    asm.add(0, 24, 9)
    asm.bl("_eval_stage2_obj")
    asm.cbnz(0, err_lbl)
    asm.str_d_reg_lsl3(0, 23, 25)

    asm.ldr_d(1, 23, 0)
    asm.fcmp_d(0, 1)
    asm.b_cond("vs", err_lbl)
    try_expand = f"{fn_label}_try_expand"
    asm.b_cond("mi", try_expand)

    asm.sub_imm(9, 21, 1)
    asm.ldr_d_reg_lsl3(1, 23, 9)
    asm.fcmp_d(0, 1)
    asm.b_cond("vs", err_lbl)
    try_contract = f"{fn_label}_try_contract"
    asm.b_cond("ge", try_contract)

    accept_xr = f"{fn_label}_accept_xr"
    asm.label(accept_xr)
    asm.movz(9, 0)
    ac_xr_l = f"{fn_label}_ac_xr_l"
    ac_xr_d = f"{fn_label}_ac_xr_d"
    asm.label(ac_xr_l)
    asm.cmp(9, 21)
    asm.b_cond("hs", ac_xr_d)
    asm.add(10, 21, 9)
    asm.ldr_d_reg_lsl3(1, 24, 10)
    asm.add(11, 27, 9)
    asm.str_d_reg_lsl3(1, 22, 11)
    asm.add_imm(9, 9, 1)
    asm.b(ac_xr_l)
    asm.label(ac_xr_d)
    asm.ldr_d_reg_lsl3(0, 23, 25)
    asm.str_d_reg_lsl3(0, 23, 21)
    next_iter = f"{fn_label}_next_iter"
    asm.b(next_iter)

    # Expansion
    asm.label(try_expand)
    asm.ldr_d_lit(3, two_lbl)
    asm.movz(9, 0)
    exp_j = f"{fn_label}_exp_j"
    exp_j_done = f"{fn_label}_exp_j_done"
    asm.label(exp_j)
    asm.cmp(9, 21)
    asm.b_cond("hs", exp_j_done)
    asm.ldr_d_reg_lsl3(0, 24, 9)
    asm.add(10, 21, 9)
    asm.ldr_d_reg_lsl3(1, 24, 10)
    asm.fsub_d(2, 1, 0)
    asm.fmadd_d(2, 3, 2, 0)
    asm.add(11, 10, 21)
    asm.str_d_reg_lsl3(2, 24, 11)
    asm.add_imm(9, 9, 1)
    asm.b(exp_j)
    asm.label(exp_j_done)

    asm.lsl_imm(9, 21, 4)
    asm.add(0, 24, 9)
    asm.bl("_eval_stage2_obj")
    asm.cbnz(0, err_lbl)
    asm.ldr_d_reg_lsl3(1, 23, 25)
    asm.fcmp_d(0, 1)
    asm.b_cond("vs", err_lbl)
    asm.b_cond("ge", accept_xr)

    asm.str_d_reg_lsl3(0, 23, 21)
    asm.movz(9, 0)
    ac_xe_l = f"{fn_label}_ac_xe_l"
    ac_xe_d = f"{fn_label}_ac_xe_d"
    asm.label(ac_xe_l)
    asm.cmp(9, 21)
    asm.b_cond("hs", ac_xe_d)
    asm.lsl_imm(10, 21, 1)
    asm.add(10, 10, 9)
    asm.ldr_d_reg_lsl3(1, 24, 10)
    asm.add(11, 27, 9)
    asm.str_d_reg_lsl3(1, 22, 11)
    asm.add_imm(9, 9, 1)
    asm.b(ac_xe_l)
    asm.label(ac_xe_d)
    asm.b(next_iter)

    # Contraction
    asm.label(try_contract)
    asm.ldr_d_reg_lsl3(0, 23, 25)
    asm.ldr_d_reg_lsl3(1, 23, 21)
    asm.fcmp_d(0, 1)
    asm.b_cond("vs", err_lbl)
    inside_c = f"{fn_label}_inside_c"
    asm.b_cond("ge", inside_c)

    asm.ldr_d_lit(3, half_lbl)
    asm.movz(9, 0)
    oc_j = f"{fn_label}_oc_j"
    oc_j_done = f"{fn_label}_oc_j_done"
    asm.label(oc_j)
    asm.cmp(9, 21)
    asm.b_cond("hs", oc_j_done)
    asm.ldr_d_reg_lsl3(0, 24, 9)
    asm.add(10, 21, 9)
    asm.ldr_d_reg_lsl3(1, 24, 10)
    asm.fsub_d(2, 1, 0)
    asm.fmadd_d(2, 3, 2, 0)
    asm.add(11, 21, 21)
    asm.add(11, 11, 21)
    asm.add(11, 11, 9)
    asm.str_d_reg_lsl3(2, 24, 11)
    asm.add_imm(9, 9, 1)
    asm.b(oc_j)
    asm.label(oc_j_done)

    asm.add(9, 21, 21)
    asm.add(9, 9, 21)
    asm.lsl_imm(9, 9, 3)
    asm.add(0, 24, 9)
    asm.bl("_eval_stage2_obj")
    asm.cbnz(0, err_lbl)
    asm.ldr_d_reg_lsl3(1, 23, 25)
    asm.fcmp_d(0, 1)
    asm.b_cond("vs", err_lbl)
    do_shrink = f"{fn_label}_do_shrink"
    asm.b_cond("gt", do_shrink)
    accept_xc = f"{fn_label}_accept_xc"
    asm.b(accept_xc)

    asm.label(inside_c)
    asm.ldr_d_lit(3, half_lbl)
    asm.movz(9, 0)
    ic_j = f"{fn_label}_ic_j"
    ic_j_done = f"{fn_label}_ic_j_done"
    asm.label(ic_j)
    asm.cmp(9, 21)
    asm.b_cond("hs", ic_j_done)
    asm.ldr_d_reg_lsl3(0, 24, 9)
    asm.add(10, 27, 9)
    asm.ldr_d_reg_lsl3(1, 22, 10)
    asm.fsub_d(2, 1, 0)
    asm.fmadd_d(2, 3, 2, 0)
    asm.add(11, 21, 21)
    asm.add(11, 11, 21)
    asm.add(11, 11, 9)
    asm.str_d_reg_lsl3(2, 24, 11)
    asm.add_imm(9, 9, 1)
    asm.b(ic_j)
    asm.label(ic_j_done)

    asm.add(9, 21, 21)
    asm.add(9, 9, 21)
    asm.lsl_imm(9, 9, 3)
    asm.add(0, 24, 9)
    asm.bl("_eval_stage2_obj")
    asm.cbnz(0, err_lbl)
    asm.ldr_d_reg_lsl3(1, 23, 21)
    asm.fcmp_d(0, 1)
    asm.b_cond("vs", err_lbl)
    asm.b_cond("ge", do_shrink)

    asm.label(accept_xc)
    asm.str_d_reg_lsl3(0, 23, 21)
    asm.movz(9, 0)
    ac_xc_l = f"{fn_label}_ac_xc_l"
    ac_xc_d = f"{fn_label}_ac_xc_d"
    asm.label(ac_xc_l)
    asm.cmp(9, 21)
    asm.b_cond("hs", ac_xc_d)
    asm.add(10, 21, 21)
    asm.add(10, 10, 21)
    asm.add(10, 10, 9)
    asm.ldr_d_reg_lsl3(1, 24, 10)
    asm.add(11, 27, 9)
    asm.str_d_reg_lsl3(1, 22, 11)
    asm.add_imm(9, 9, 1)
    asm.b(ac_xc_l)
    asm.label(ac_xc_d)
    asm.b(next_iter)

    # Shrink
    asm.label(do_shrink)
    asm.movz(20, 1)
    sh_i = f"{fn_label}_sh_i"
    sh_done = f"{fn_label}_sh_done"
    asm.label(sh_i)
    asm.cmp(20, 25)
    asm.b_cond("hs", sh_done)
    asm.ldr_d_lit(3, half_lbl)
    asm.mul(10, 20, 21)
    asm.movz(11, 0)
    sh_j = f"{fn_label}_sh_j"
    sh_j_done = f"{fn_label}_sh_j_done"
    asm.label(sh_j)
    asm.cmp(11, 21)
    asm.b_cond("hs", sh_j_done)
    asm.ldr_d_reg_lsl3(0, 22, 11)
    asm.add(12, 10, 11)
    asm.ldr_d_reg_lsl3(1, 22, 12)
    asm.fsub_d(1, 1, 0)
    asm.fmadd_d(1, 3, 1, 0)
    asm.str_d_reg_lsl3(1, 22, 12)
    asm.add_imm(11, 11, 1)
    asm.b(sh_j)
    asm.label(sh_j_done)
    asm.lsl_imm(10, 10, 3)
    asm.add(0, 22, 10)
    asm.bl("_eval_stage2_obj")
    asm.cbnz(0, err_lbl)
    asm.str_d_reg_lsl3(0, 23, 20)
    asm.add_imm(20, 20, 1)
    asm.b(sh_i)
    asm.label(sh_done)

    asm.label(next_iter)
    asm.add_imm(26, 26, 1)
    asm.b(iter_loop)

    asm.label(conv_lbl)
    asm.str(26, 19, CTX_CUR_N_ITER)
    asm.mov(0, 22)
    asm.bl("_eval_stage2_obj")
    asm.cbnz(0, err_lbl)
    asm.movz(0, 0)
    asm.b(ret_lbl)

    asm.label(err_lbl)
    asm.movz(0, 1)
    asm.label(ret_lbl)
    asm.ldp_post(26, 27, SP, 16)
    asm.ldp_post(24, 25, SP, 16)
    asm.ldp_post(22, 23, SP, 16)
    asm.ldp_post(20, 21, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_run_single_estimation(asm: Arm64Asm, fn_label: str = "_run_single_est") -> None:
    """Execute full Stage 1 (weighted poly OLS via per-firm Gram or direct NEON) + Stage 2."""
    one_lbl = f"{fn_label}_one"
    asm.add_f64_const(one_lbl, 1.0)

    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(20, 21, SP, -16)
    asm.stp_pre(22, 23, SP, -16)
    asm.stp_pre(24, 25, SP, -16)
    asm.stp_pre(26, 27, SP, -16)

    asm.ldr(20, 19, CTX_N)
    asm.ldr(21, 19, CTX_K1)
    asm.ldr(22, 19, CTX_P_X1)
    asm.ldr(23, 19, CTX_P_XTWX)
    asm.ldr(24, 19, CTX_P_XTWY)

    # --- Stage 1: Use precomputed per-firm Gram if enabled (8x faster bootstrap!) ---
    asm.ldr(9, 19, CTX_USE_FIRM_GRAM)
    s1_direct = f"{fn_label}_s1_direct"
    s1_solve = f"{fn_label}_s1_solve"
    asm.cbz(9, s1_direct)

    # Zero tri_buf (length gram_stride)
    asm.ldr(25, 19, CTX_GRAM_STRIDE)
    asm.ldr(0, 19, CTX_P_TRI_BUF)
    asm.mov(1, 25)
    asm.bl("_zero_f64_neon")

    # Sum w_g * firm_gram[g] over active firms (w_g != 0)
    asm.ldr(26, 19, CTX_G)
    asm.movz(27, 0)  # g = 0 .. G-1
    fg_l = f"{fn_label}_fg_l"
    fg_d = f"{fn_label}_fg_d"
    fg_skip = f"{fn_label}_fg_skip"
    asm.label(fg_l)
    asm.cmp(27, 26)
    asm.b_cond("hs", fg_d)
    asm.ldr(9, 19, CTX_P_FIRM_MULT)
    asm.ldr_d_reg_lsl3(0, 9, 27)
    asm.fcmp_d_zero(0)
    asm.b_cond("eq", fg_skip)
    asm.mul(10, 27, 25)
    asm.lsl_imm(10, 10, 3)
    asm.ldr(1, 19, CTX_P_FIRM_GRAM)
    asm.add(1, 1, 10)
    asm.ldr(0, 19, CTX_P_TRI_BUF)
    asm.mov(2, 25)
    asm.bl("_axpy_f64_neon")
    asm.label(fg_skip)
    asm.add_imm(27, 27, 1)
    asm.b(fg_l)
    asm.label(fg_d)

    # Unpack upper triangle from tri_buf -> symmetric XtWX, and tail K1 -> XtWY
    asm.ldr(9, 19, CTX_P_TRI_BUF)
    asm.movz(10, 0)  # idx in tri_buf
    asm.movz(11, 0)  # a = 0..K1-1
    up_a = f"{fn_label}_up_a"
    up_a_d = f"{fn_label}_up_a_d"
    asm.label(up_a)
    asm.cmp(11, 21)
    asm.b_cond("hs", up_a_d)
    asm.mov(12, 11)  # b = a..K1-1
    up_b = f"{fn_label}_up_b"
    up_b_d = f"{fn_label}_up_b_d"
    asm.label(up_b)
    asm.cmp(12, 21)
    asm.b_cond("hs", up_b_d)
    asm.ldr_d_reg_lsl3(0, 9, 10)
    asm.mul(13, 11, 21)
    asm.add(13, 13, 12)
    asm.str_d_reg_lsl3(0, 23, 13)
    asm.mul(14, 12, 21)
    asm.add(14, 14, 11)
    asm.str_d_reg_lsl3(0, 23, 14)
    asm.add_imm(10, 10, 1)
    asm.add_imm(12, 12, 1)
    asm.b(up_b)
    asm.label(up_b_d)
    asm.add_imm(11, 11, 1)
    asm.b(up_a)
    asm.label(up_a_d)

    asm.mov(0, 24)
    asm.add(1, 9, 10, shift_lsl=3)
    asm.mov(2, 21)
    asm.bl("_copy_f64_neon")
    asm.b(s1_solve)

    # --- Direct weighted Stage 1 fallback (used when B == 0 or giant G) ---
    asm.label(s1_direct)
    asm.movz(25, 0)
    s1_a = f"{fn_label}_s1_a"
    s1_a_done = f"{fn_label}_s1_a_done"
    asm.label(s1_a)
    asm.cmp(25, 21)
    asm.b_cond("hs", s1_a_done)
    asm.mul(9, 25, 20)
    asm.lsl_imm(9, 9, 3)
    asm.ldr(0, 19, CTX_P_TMP_N)
    asm.ldr(1, 19, CTX_P_W_OBS)
    asm.add(2, 22, 9)
    asm.mov(3, 20)
    asm.bl("_vmul_f64_neon")

    asm.ldr(0, 19, CTX_P_TMP_N)
    asm.ldr(1, 19, CTX_P_Y)
    asm.mov(2, 20)
    asm.bl("_dot_f64_neon")
    asm.str_d_reg_lsl3(0, 24, 25)

    asm.mov(26, 25)
    s1_b = f"{fn_label}_s1_b"
    s1_b_done = f"{fn_label}_s1_b_done"
    asm.label(s1_b)
    asm.cmp(26, 21)
    asm.b_cond("hs", s1_b_done)
    asm.mul(9, 26, 20)
    asm.lsl_imm(9, 9, 3)
    asm.ldr(0, 19, CTX_P_TMP_N)
    asm.add(1, 22, 9)
    asm.mov(2, 20)
    asm.bl("_dot_f64_neon")
    asm.mul(9, 25, 21)
    asm.add(9, 9, 26)
    asm.str_d_reg_lsl3(0, 23, 9)
    asm.mul(10, 26, 21)
    asm.add(10, 10, 25)
    asm.str_d_reg_lsl3(0, 23, 10)
    asm.add_imm(26, 26, 1)
    asm.b(s1_b)
    asm.label(s1_b_done)
    asm.add_imm(25, 25, 1)
    asm.b(s1_a)
    asm.label(s1_a_done)

    # Solve Stage 1 normal equations (K1 x K1)
    asm.label(s1_solve)
    asm.mov(0, 23)
    asm.mov(1, 24)
    asm.mov(2, 21)
    asm.bl("_solve_gepp")
    s1_ok = f"{fn_label}_s1_ok"
    asm.cbz(0, s1_ok)
    emit_exit(asm, 13)
    asm.label(s1_ok)

    asm.ldr(0, 19, CTX_P_GAMMA)
    asm.mov(1, 24)
    asm.mov(2, 21)
    asm.bl("_copy_f64_neon")

    # Compute phi_hat = sum_a gamma[a] * X1[a]
    asm.ldr(0, 19, CTX_P_PHI)
    asm.mov(1, 20)
    asm.bl("_zero_f64_neon")

    asm.movz(25, 0)
    phi_l = f"{fn_label}_phi_l"
    phi_d = f"{fn_label}_phi_d"
    asm.label(phi_l)
    asm.cmp(25, 21)
    asm.b_cond("hs", phi_d)
    asm.ldr(9, 19, CTX_P_GAMMA)
    asm.ldr_d_reg_lsl3(0, 9, 25)
    asm.mul(10, 25, 20)
    asm.lsl_imm(10, 10, 3)
    asm.ldr(0, 19, CTX_P_PHI)
    asm.add(1, 22, 10)
    asm.mov(2, 20)
    asm.bl("_axpy_f64_neon")
    asm.add_imm(25, 25, 1)
    asm.b(phi_l)
    asm.label(phi_d)

    # Verify Stage-1 fitted phi_hat is completely finite (catch X1 * gamma overflow)
    asm.ldr(0, 19, CTX_P_PHI)
    asm.mov(1, 20)
    asm.bl("_check_finite_arr")
    phi_fin_ok = f"{fn_label}_phi_fin_ok"
    asm.cbz(0, phi_fin_ok)
    emit_exit(asm, 13)
    asm.label(phi_fin_ok)

    # Gather active phi_cur[r] = phi[cur_lag_cur[r]] and phi_prev[r] = phi[cur_lag_prev[r]]
    asm.ldr(20, 19, CTX_CUR_N_LAG)  # x20 = cur_n_lag
    asm.ldr(9, 19, CTX_P_PHI)
    asm.ldr(10, 19, CTX_P_CUR_LAG_CUR)
    asm.ldr(11, 19, CTX_P_CUR_LAG_PREV)
    asm.ldr(12, 19, CTX_P_PHI_CUR)
    asm.ldr(13, 19, CTX_P_PHI_PREV)
    asm.movz(14, 0)
    gath_l = f"{fn_label}_gath_l"
    gath_d = f"{fn_label}_gath_d"
    asm.label(gath_l)
    asm.cmp(14, 20)
    asm.b_cond("hs", gath_d)
    asm.ldr_reg_lsl3(15, 10, 14)
    asm.ldr_d_reg_lsl3(0, 9, 15)
    asm.str_d_reg_lsl3(0, 12, 14)
    asm.ldr_reg_lsl3(15, 11, 14)
    asm.ldr_d_reg_lsl3(0, 9, 15)
    asm.str_d_reg_lsl3(0, 13, 14)
    asm.add_imm(14, 14, 1)
    asm.b(gath_l)
    asm.label(gath_d)

    # Branch on method: 0 = OP/LP, 1 = ACF
    asm.ldr(21, 19, CTX_METHOD)
    acf_s2 = f"{fn_label}_acf_s2"
    asm.cbnz(21, acf_s2)

    # --- OP/LP Stage 2 setup ---
    asm.ldr(22, 19, CTX_N_FREE)
    asm.ldr(23, 19, CTX_N_STATE)
    asm.str(23, 19, CTX_CUR_DIM)

    asm.ldr(0, 19, CTX_P_Y_CLEAN_CUR)
    asm.ldr(1, 19, CTX_P_CUR_Y_CUR)
    asm.mov(2, 20)
    asm.bl("_copy_f64_neon")

    asm.ldr(27, 19, CTX_N_LAG)  # col stride = N_lag
    asm.lsl_imm(27, 27, 3)      # col stride bytes

    asm.movz(25, 0)
    bf_l = f"{fn_label}_bf_l"
    bf_d = f"{fn_label}_bf_d"
    asm.label(bf_l)
    asm.cmp(25, 22)
    asm.b_cond("hs", bf_d)
    asm.ldr(9, 19, CTX_P_GAMMA)
    asm.add_imm(10, 25, 1)
    asm.ldr_d_reg_lsl3(0, 9, 10)
    asm.ldr(11, 19, CTX_P_BETA_TMP)
    asm.str_d_reg_lsl3(0, 11, 25)

    asm.mul(26, 25, 27)  # j * N_lag * 8

    asm.fneg_d(0, 0)
    asm.ldr(0, 19, CTX_P_PHI_CUR)
    asm.ldr(1, 19, CTX_P_CUR_X_CUR)
    asm.add(1, 1, 26)
    asm.mov(2, 20)
    asm.bl("_axpy_f64_neon")

    asm.ldr(11, 19, CTX_P_BETA_TMP)
    asm.ldr_d_reg_lsl3(0, 11, 25)
    asm.fneg_d(0, 0)
    asm.ldr(0, 19, CTX_P_PHI_PREV)
    asm.ldr(1, 19, CTX_P_CUR_X_PREV)
    asm.add(1, 1, 26)
    asm.mov(2, 20)
    asm.bl("_axpy_f64_neon")

    asm.ldr(11, 19, CTX_P_BETA_TMP)
    asm.ldr_d_reg_lsl3(0, 11, 25)
    asm.fneg_d(0, 0)
    asm.ldr(0, 19, CTX_P_Y_CLEAN_CUR)
    asm.ldr(1, 19, CTX_P_CUR_X_CUR)
    asm.add(1, 1, 26)
    asm.mov(2, 20)
    asm.bl("_axpy_f64_neon")

    asm.add_imm(25, 25, 1)
    asm.b(bf_l)
    asm.label(bf_d)

    asm.ldr(24, 19, CTX_P_THETA0)
    asm.add(24, 24, 22, shift_lsl=3)

    asm.ldr(9, 19, CTX_FLAGS)
    oplp_opt = f"{fn_label}_oplp_opt"
    asm.tbz(9, 0, oplp_opt)
    asm.mov(0, 24)
    asm.bl("_eval_stage2_obj")
    oplp_ev_ok = f"{fn_label}_oplp_ev_ok"
    asm.cbz(0, oplp_ev_ok)
    emit_exit(asm, 14)
    asm.label(oplp_ev_ok)
    asm.movz(9, 0)
    asm.str(9, 19, CTX_CUR_N_ITER)
    asm.ldr(0, 19, CTX_P_BETA_TMP)
    asm.add(0, 0, 22, shift_lsl=3)
    asm.mov(1, 24)
    asm.mov(2, 23)
    asm.bl("_copy_f64_neon")
    done_all = f"{fn_label}_done"
    asm.b(done_all)

    asm.label(oplp_opt)
    asm.mov(0, 24)
    asm.bl("_nelder_mead")
    oplp_nm_ok = f"{fn_label}_oplp_nm_ok"
    asm.cbz(0, oplp_nm_ok)
    emit_exit(asm, 14)
    asm.label(oplp_nm_ok)
    asm.ldr(0, 19, CTX_P_BETA_TMP)
    asm.add(0, 0, 22, shift_lsl=3)
    asm.ldr(1, 19, CTX_P_SIMPLEX)
    asm.mov(2, 23)
    asm.bl("_copy_f64_neon")
    asm.b(done_all)

    # --- ACF Stage 2 setup ---
    asm.label(acf_s2)
    asm.ldr(22, 19, CTX_D)
    asm.str(22, 19, CTX_CUR_DIM)

    asm.ldr(23, 19, CTX_P_XTWX)
    asm.ldr(24, 19, CTX_P_CUR_Z)
    asm.ldr(27, 19, CTX_N_LAG)
    asm.lsl_imm(27, 27, 3)  # col stride bytes = N_lag * 8

    asm.movz(25, 0)
    zwz_a = f"{fn_label}_zwz_a"
    zwz_a_done = f"{fn_label}_zwz_a_done"
    asm.label(zwz_a)
    asm.cmp(25, 22)
    asm.b_cond("hs", zwz_a_done)
    asm.mul(9, 25, 27)
    asm.ldr(0, 19, CTX_P_TMP_N)
    asm.ldr(1, 19, CTX_P_CUR_W_LAG)
    asm.add(2, 24, 9)
    asm.mov(3, 20)
    asm.bl("_vmul_f64_neon")

    asm.mov(26, 25)
    zwz_b = f"{fn_label}_zwz_b"
    zwz_b_done = f"{fn_label}_zwz_b_done"
    asm.label(zwz_b)
    asm.cmp(26, 22)
    asm.b_cond("hs", zwz_b_done)
    asm.mul(9, 26, 27)
    asm.ldr(0, 19, CTX_P_TMP_N)
    asm.add(1, 24, 9)
    asm.mov(2, 20)
    asm.bl("_dot_f64_neon")
    asm.mul(9, 25, 22)
    asm.add(9, 9, 26)
    asm.str_d_reg_lsl3(0, 23, 9)
    asm.mul(10, 26, 22)
    asm.add(10, 10, 25)
    asm.str_d_reg_lsl3(0, 23, 10)
    asm.add_imm(26, 26, 1)
    asm.b(zwz_b)
    asm.label(zwz_b_done)
    asm.add_imm(25, 25, 1)
    asm.b(zwz_a)
    asm.label(zwz_a_done)

    # Invert ZWZ -> W_acf = (ZWZ)^{-1} / w_tot
    asm.movz(25, 0)
    inv_c = f"{fn_label}_inv_c"
    inv_c_done = f"{fn_label}_inv_c_done"
    asm.label(inv_c)
    asm.cmp(25, 22)
    asm.b_cond("hs", inv_c_done)
    asm.ldr(0, 19, CTX_P_MATD)
    asm.mov(1, 23)
    asm.mul(2, 22, 22)
    asm.bl("_copy_f64_neon")

    asm.ldr(26, 19, CTX_P_MATD)
    asm.add_imm(26, 26, 288)
    asm.mov(0, 26)
    asm.mov(1, 22)
    asm.bl("_zero_f64_neon")
    asm.ldr_d_lit(0, one_lbl)
    asm.str_d_reg_lsl3(0, 26, 25)

    asm.ldr(0, 19, CTX_P_MATD)
    asm.mov(1, 26)
    asm.mov(2, 22)
    asm.bl("_solve_gepp")
    inv_ok = f"{fn_label}_inv_ok"
    asm.cbz(0, inv_ok)
    emit_exit(asm, 13)
    asm.label(inv_ok)

    asm.ldr_d(1, 19, CTX_W_TOT)
    asm.ldr(27, 19, CTX_P_W_ACF)
    asm.movz(9, 0)
    st_w = f"{fn_label}_st_w"
    st_w_done = f"{fn_label}_st_w_done"
    asm.label(st_w)
    asm.cmp(9, 22)
    asm.b_cond("hs", st_w_done)
    asm.ldr_d_reg_lsl3(0, 26, 9)
    asm.fdiv_d(0, 0, 1)
    asm.mul(10, 9, 22)
    asm.add(10, 10, 25)
    asm.str_d_reg_lsl3(0, 27, 10)
    asm.add_imm(9, 9, 1)
    asm.b(st_w)
    asm.label(st_w_done)

    asm.add_imm(25, 25, 1)
    asm.b(inv_c)
    asm.label(inv_c_done)

    asm.ldr(24, 19, CTX_P_THETA0)
    asm.ldr(9, 19, CTX_FLAGS)
    acf_opt = f"{fn_label}_acf_opt"
    asm.tbz(9, 0, acf_opt)
    asm.mov(0, 24)
    asm.bl("_eval_stage2_obj")
    acf_ev_ok = f"{fn_label}_acf_ev_ok"
    asm.cbz(0, acf_ev_ok)
    emit_exit(asm, 14)
    asm.label(acf_ev_ok)
    asm.movz(9, 0)
    asm.str(9, 19, CTX_CUR_N_ITER)
    asm.ldr(0, 19, CTX_P_BETA_TMP)
    asm.mov(1, 24)
    asm.mov(2, 22)
    asm.bl("_copy_f64_neon")
    asm.b(done_all)

    asm.label(acf_opt)
    asm.mov(0, 24)
    asm.bl("_nelder_mead")
    acf_nm_ok = f"{fn_label}_acf_nm_ok"
    asm.cbz(0, acf_nm_ok)
    emit_exit(asm, 14)
    asm.label(acf_nm_ok)
    asm.ldr(0, 19, CTX_P_BETA_TMP)
    asm.ldr(1, 19, CTX_P_SIMPLEX)
    asm.mov(2, 22)
    asm.bl("_copy_f64_neon")

    asm.label(done_all)
    asm.ldp_post(26, 27, SP, 16)
    asm.ldp_post(24, 25, SP, 16)
    asm.ldp_post(22, 23, SP, 16)
    asm.ldp_post(20, 21, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def build_prodfn_arm64(out_path: pathlib.Path | None = None) -> dict:
    """Assemble and sign the standalone ARM64+NEON Mach-O executable."""
    asm = Arm64Asm()
    asm.add_f64_const("_const_one", 1.0)
    asm.add_f64_const("_const_four", 4.0)

    # =========================================================================
    # ENTRYPOINT: _start(argc=x0, argv=x1)
    # =========================================================================
    asm.label("_start")
    asm.cmp_imm(0, 3)
    args_ok = "_args_ok"
    asm.b_cond("hs", args_ok)
    emit_exit(asm, 1)
    asm.label(args_ok)

    asm.ldr(20, 1, 8)   # argv[1] = input.bin
    asm.ldr(21, 1, 16)  # argv[2] = output.bin

    asm.mov(0, 20)
    asm.movz(1, 128)
    asm.bl("_open_mmap_ro")
    asm.mov(22, 0)  # in_ptr
    asm.mov(23, 1)  # in_size

    # Header magic & dimension bounds validation
    asm.ldr(9, 22, 0)
    asm.mov_imm64(10, MAGIC_IN)
    asm.cmp(9, 10)
    hdr_magic_ok = "_hdr_magic_ok"
    asm.b_cond("eq", hdr_magic_ok)
    emit_exit(asm, 10)
    asm.label(hdr_magic_ok)

    asm.ldr(9, 22, 8)
    asm.cmp_imm(9, 1)
    m_ok = "_m_ok"
    asm.b_cond("ls", m_ok)
    emit_exit(asm, 10)
    asm.label(m_ok)

    asm.ldr(24, 22, 16)  # N
    asm.cmp_imm(24, 4)
    n_lo_ok = "_n_lo_ok"
    asm.b_cond("hs", n_lo_ok)
    emit_exit(asm, 10)
    asm.label(n_lo_ok)
    asm.mov_imm64(10, 1_000_000)
    asm.cmp(24, 10)
    n_hi_ok = "_n_hi_ok"
    asm.b_cond("ls", n_hi_ok)
    emit_exit(asm, 10)
    asm.label(n_hi_ok)

    asm.ldr(25, 22, 24)  # G
    asm.cmp_imm(25, 2)
    g_lo_ok = "_g_lo_ok"
    asm.b_cond("hs", g_lo_ok)
    emit_exit(asm, 10)
    asm.label(g_lo_ok)
    asm.cmp(25, 24)
    g_hi_ok = "_g_hi_ok"
    asm.b_cond("ls", g_hi_ok)
    emit_exit(asm, 10)
    asm.label(g_hi_ok)

    asm.ldr(26, 22, 32)  # N_lag
    asm.cmp_imm(26, 4)
    nl_lo_ok = "_nl_lo_ok"
    asm.b_cond("hs", nl_lo_ok)
    emit_exit(asm, 10)
    asm.label(nl_lo_ok)
    asm.cmp(26, 24)
    nl_hi_ok = "_nl_hi_ok"
    asm.b_cond("lo", nl_hi_ok)
    emit_exit(asm, 10)
    asm.label(nl_hi_ok)

    asm.ldr(9, 22, 48)   # n_free
    asm.ldr(10, 22, 56)  # n_state
    asm.cmp_imm(9, 1)
    nf_ok = "_nf_ok"
    asm.b_cond("hs", nf_ok)
    emit_exit(asm, 10)
    asm.label(nf_ok)
    asm.cmp_imm(9, 4)
    nf_ok2 = "_nf_ok2"
    asm.b_cond("ls", nf_ok2)
    emit_exit(asm, 10)
    asm.label(nf_ok2)
    asm.cmp_imm(10, 1)
    ns_ok = "_ns_ok"
    asm.b_cond("hs", ns_ok)
    emit_exit(asm, 10)
    asm.label(ns_ok)
    asm.cmp_imm(10, 4)
    ns_ok2 = "_ns_ok2"
    asm.b_cond("ls", ns_ok2)
    emit_exit(asm, 10)
    asm.label(ns_ok2)

    asm.add(27, 9, 10)   # D
    asm.cmp_imm(27, 6)
    d_ok = "_d_ok"
    asm.b_cond("ls", d_ok)
    emit_exit(asm, 10)
    asm.label(d_ok)

    asm.ldr(28, 22, 40)  # K1
    asm.add_imm(11, 27, 1)
    asm.cmp(28, 11)
    k1_lo = "_k1_lo"
    asm.b_cond("hs", k1_lo)
    emit_exit(asm, 10)
    asm.label(k1_lo)
    asm.cmp_imm(28, 64)
    k1_hi = "_k1_hi"
    asm.b_cond("ls", k1_hi)
    emit_exit(asm, 10)
    asm.label(k1_hi)

    asm.ldr(9, 22, 64)   # B
    asm.mov_imm64(10, 100_000)
    asm.cmp(9, 10)
    b_ok = "_b_ok"
    asm.b_cond("ls", b_ok)
    emit_exit(asm, 10)
    asm.label(b_ok)

    asm.ldr(11, 22, 80)  # max_iter
    asm.cmp_imm(11, 1)
    mi_lo = "_mi_lo"
    asm.b_cond("hs", mi_lo)
    emit_exit(asm, 10)
    asm.label(mi_lo)
    asm.mov_imm64(10, 10_000)
    asm.cmp(11, 10)
    mi_hi = "_mi_hi"
    asm.b_cond("ls", mi_hi)
    emit_exit(asm, 10)
    asm.label(mi_hi)

    asm.ldr(12, 22, 88)  # flags: only bit 0 (FLAG_EVAL_ONLY=1) is defined
    asm.cmp_imm(12, 1)
    flags_ok = "_flags_ok"
    asm.b_cond("ls", flags_ok)
    emit_exit(asm, 10)
    asm.label(flags_ok)

    asm.ldr(12, 22, 120)  # reserved == 0
    res_ok = "_res_ok"
    asm.cbz(12, res_ok)
    emit_exit(asm, 10)
    asm.label(res_ok)

    # Overflow-safe expected input payload size check
    asm.movz(12, 0)
    asm.add(12, 12, 27)
    asm.add(12, 12, 24)
    asm.add(12, 12, 26, shift_lsl=1)
    asm.add(12, 12, 24)
    asm.mul(13, 28, 24)
    asm.umulh(14, 28, 24)
    ovf_fail = "_ovf_fail"
    asm.cbnz(14, ovf_fail)
    asm.adds(12, 12, 13)
    asm.b_cond("cs", ovf_fail)
    asm.mul(13, 27, 24)
    asm.adds(12, 12, 13)
    asm.b_cond("cs", ovf_fail)
    asm.mul(13, 27, 26)
    asm.adds(12, 12, 13)
    asm.b_cond("cs", ovf_fail)
    asm.lsr_imm(14, 12, 61)
    asm.cbnz(14, ovf_fail)
    asm.lsl_imm(12, 12, 3)
    asm.movz(13, 128)
    asm.adds(12, 12, 13)
    asm.b_cond("cs", ovf_fail)
    asm.cmp(23, 12)
    sz_ok = "_sz_ok"
    asm.b_cond("eq", sz_ok)
    asm.label(ovf_fail)
    emit_exit(asm, 10)
    asm.label(sz_ok)

    # Validate step > 0, xtol >= 0, ftol >= 0 finite
    asm.ldr_d(0, 22, 96)
    asm.ldr_d(1, 22, 104)
    asm.ldr_d(2, 22, 112)
    _emit_check_f64_finite_reg(asm, 0, 13, 14, 15, ovf_fail)
    _emit_check_f64_finite_reg(asm, 1, 13, 14, 15, ovf_fail)
    _emit_check_f64_finite_reg(asm, 2, 13, 14, 15, ovf_fail)
    asm.fcmp_d_zero(0)
    step_pos = "_step_pos"
    asm.b_cond("gt", step_pos)
    emit_exit(asm, 10)
    asm.label(step_pos)
    asm.fcmp_d_zero(1)
    xt_ok = "_xt_ok"
    asm.b_cond("ge", xt_ok)
    emit_exit(asm, 10)
    asm.label(xt_ok)
    asm.fcmp_d_zero(2)
    ft_ok = "_ft_ok"
    asm.b_cond("ge", ft_ok)
    emit_exit(asm, 10)
    asm.label(ft_ok)

    # Decide whether per-firm Stage-1 Gram acceleration is active: B > 0 and G * stride <= 4_000_000
    # stride = K1*(K1+1)/2 + K1
    asm.add_imm(15, 28, 1)
    asm.mul(15, 15, 28)
    asm.lsr_imm(15, 15, 1)
    asm.add(15, 15, 28)       # x15 = gram_stride
    asm.movz(16, 0)           # x16 = use_firm_gram = 0
    asm.movz(17, 0)           # x17 = firm_gram_elems = 0
    no_fg = "_no_fg"
    asm.cbz(9, no_fg)         # B == 0 -> skip
    asm.mul(14, 25, 15)       # G * stride
    asm.mov_imm64(13, 4_000_000)
    asm.cmp(14, 13)
    asm.b_cond("hi", no_fg)
    asm.movz(16, 1)
    asm.mov(17, 14)
    asm.label(no_fg)

    # Compute out_buf_len and total anonymous mmap size (OUTSIDE timer!)
    asm.lsl_imm(12, 27, 1)
    asm.add(12, 12, 24)
    asm.add(12, 12, 24)
    asm.add(12, 12, 24)
    asm.mul(13, 9, 27)
    asm.add(12, 12, 13)
    asm.lsl_imm(12, 12, 3)
    asm.add_imm(12, 12, 72)   # x12 = out_buf_len

    # scratch_elems = 5*D*N_lag + 12*N_lag + G + 3*N + K1*K1 + 2*K1 + firm_gram_elems + gram_stride + 4096
    asm.movz(14, 5)
    asm.mul(13, 27, 26)
    asm.mul(13, 13, 14)
    asm.movz(14, 12)
    asm.mul(14, 14, 26)
    asm.add(13, 13, 14)
    asm.add(13, 13, 25)
    asm.add(13, 13, 24)
    asm.add(13, 13, 24)
    asm.add(13, 13, 24)
    asm.mul(14, 28, 28)
    asm.add(13, 13, 14)
    asm.add(13, 13, 28, shift_lsl=1)
    asm.add(13, 13, 17)       # + firm_gram_elems
    asm.add(13, 13, 15)       # + gram_stride
    asm.mov_imm64(14, 4096)
    asm.add(13, 13, 14)
    asm.lsl_imm(13, 13, 3)
    asm.add(13, 13, 12)
    asm.mov_imm64(14, 0x20000)
    asm.add(13, 13, 14)

    asm.stp_pre(12, 15, SP, -16)
    asm.stp_pre(16, 17, SP, -16)
    emit_mmap_anon(asm, 13, 19, err_code=6)
    asm.ldp_post(16, 17, SP, 16)
    asm.ldp_post(12, 15, SP, 16)

    # Populate CTX fields
    asm.str(22, 19, CTX_IN_PTR)
    asm.str(23, 19, CTX_IN_SIZE)
    asm.str(21, 19, CTX_OUT_PATH)
    asm.ldr(9, 22, 8)
    asm.str(9, 19, CTX_METHOD)
    asm.str(24, 19, CTX_N)
    asm.str(25, 19, CTX_G)
    asm.str(26, 19, CTX_N_LAG)
    asm.str(28, 19, CTX_K1)
    asm.ldr(9, 22, 48)
    asm.str(9, 19, CTX_N_FREE)
    asm.ldr(9, 22, 56)
    asm.str(9, 19, CTX_N_STATE)
    asm.str(27, 19, CTX_D)
    asm.ldr(9, 22, 64)
    asm.str(9, 19, CTX_B)
    asm.ldr(9, 22, 72)
    asm.str(9, 19, CTX_SEED)
    asm.ldr(9, 22, 80)
    asm.str(9, 19, CTX_MAX_ITER)
    asm.ldr(9, 22, 88)
    asm.str(9, 19, CTX_FLAGS)
    asm.ldr(9, 22, 96)
    asm.str(9, 19, CTX_STEP)
    asm.ldr(9, 22, 104)
    asm.str(9, 19, CTX_XTOL)
    asm.ldr(9, 22, 112)
    asm.str(9, 19, CTX_FTOL)
    asm.str(12, 19, CTX_OUT_BUF_LEN)
    asm.str(16, 19, CTX_USE_FIRM_GRAM)
    asm.str(15, 19, CTX_GRAM_STRIDE)

    # Input payload pointers
    asm.add_imm(9, 22, 128)
    asm.str(9, 19, CTX_P_THETA0)
    asm.add(9, 9, 27, shift_lsl=3)
    asm.str(9, 19, CTX_P_OBS_FIRM)
    asm.add(9, 9, 24, shift_lsl=3)
    asm.str(9, 19, CTX_P_LAG_CUR)
    asm.add(9, 9, 26, shift_lsl=3)
    asm.str(9, 19, CTX_P_LAG_PREV)
    asm.add(9, 9, 26, shift_lsl=3)
    asm.str(9, 19, CTX_P_Y)
    asm.add(9, 9, 24, shift_lsl=3)
    asm.str(9, 19, CTX_P_X1)
    asm.mul(10, 28, 24)
    asm.add(9, 9, 10, shift_lsl=3)
    asm.str(9, 19, CTX_P_X_PROD)
    asm.mul(10, 27, 24)
    asm.add(9, 9, 10, shift_lsl=3)
    asm.str(9, 19, CTX_P_Z)

    # Validate indices
    asm.ldr(9, 19, CTX_P_OBS_FIRM)
    asm.movz(10, 0)
    vf_l = "_vf_l"
    vf_d = "_vf_d"
    idx_bad = "_idx_bad"
    asm.label(vf_l)
    asm.cmp(10, 24)
    asm.b_cond("hs", vf_d)
    asm.ldr_reg_lsl3(11, 9, 10)
    asm.cmp(11, 25)
    asm.b_cond("hs", idx_bad)
    asm.add_imm(10, 10, 1)
    asm.b(vf_l)
    asm.label(vf_d)

    asm.ldr(10, 19, CTX_P_LAG_CUR)
    asm.ldr(11, 19, CTX_P_LAG_PREV)
    asm.movz(12, 0)
    vl_l = "_vl_l"
    vl_d = "_vl_d"
    asm.label(vl_l)
    asm.cmp(12, 26)
    asm.b_cond("hs", vl_d)
    asm.ldr_reg_lsl3(13, 10, 12)
    asm.ldr_reg_lsl3(14, 11, 12)
    asm.cmp(13, 24)
    asm.b_cond("hs", idx_bad)
    asm.cmp(14, 24)
    asm.b_cond("hs", idx_bad)
    asm.ldr_reg_lsl3(15, 9, 13)
    asm.ldr_reg_lsl3(16, 9, 14)
    asm.cmp(15, 16)
    asm.b_cond("ne", idx_bad)
    asm.add_imm(12, 12, 1)
    asm.b(vl_l)
    asm.label(idx_bad)
    emit_exit(asm, 11)
    asm.label(vl_d)

    # Validate ALL FP64 arrays finite
    asm.ldr(0, 19, CTX_P_THETA0)
    asm.mov(1, 27)
    asm.bl("_check_finite_arr")
    fin_ok1 = "_fin_ok1"
    asm.cbz(0, fin_ok1)
    emit_exit(asm, 12)
    asm.label(fin_ok1)

    asm.ldr(0, 19, CTX_P_Y)
    asm.mov(1, 24)
    asm.mul(9, 28, 24)
    asm.add(1, 1, 9)
    asm.mul(9, 27, 24)
    asm.add(1, 1, 9)
    asm.mul(9, 27, 26)
    asm.add(1, 1, 9)
    asm.bl("_check_finite_arr")
    fin_ok2 = "_fin_ok2"
    asm.cbz(0, fin_ok2)
    emit_exit(asm, 12)
    asm.label(fin_ok2)

    # Carve scratchpad pointers from arena (OUTSIDE timer!)
    asm.add_imm(20, 19, CTX_SIZE)

    asm.mul(9, 27, 26)
    asm.lsl_imm(9, 9, 3)  # D * N_lag * 8
    _emit_alloc_from_cursor(asm, 20, 9, CTX_P_X_CUR)
    _emit_alloc_from_cursor(asm, 20, 9, CTX_P_X_PREV)
    _emit_alloc_from_cursor(asm, 20, 9, CTX_P_ACT_X_CUR)
    _emit_alloc_from_cursor(asm, 20, 9, CTX_P_ACT_X_PREV)
    _emit_alloc_from_cursor(asm, 20, 9, CTX_P_ACT_Z)

    asm.lsl_imm(9, 26, 3)  # N_lag * 8
    _emit_alloc_from_cursor(asm, 20, 9, CTX_P_Y_CUR)
    _emit_alloc_from_cursor(asm, 20, 9, CTX_P_LAG_FIRM)
    _emit_alloc_from_cursor(asm, 20, 9, CTX_P_W_LAG)
    _emit_alloc_from_cursor(asm, 20, 9, CTX_P_PHI_CUR)
    _emit_alloc_from_cursor(asm, 20, 9, CTX_P_PHI_PREV)
    _emit_alloc_from_cursor(asm, 20, 9, CTX_P_Y_CLEAN_CUR)
    _emit_alloc_from_cursor(asm, 20, 9, CTX_P_OMEGA)
    _emit_alloc_from_cursor(asm, 20, 9, CTX_P_OMEGA_LAG)
    _emit_alloc_from_cursor(asm, 20, 9, CTX_P_ACT_Y_CUR)
    _emit_alloc_from_cursor(asm, 20, 9, CTX_P_ACT_W_LAG)
    _emit_alloc_from_cursor(asm, 20, 9, CTX_P_ACT_LAG_CUR)
    _emit_alloc_from_cursor(asm, 20, 9, CTX_P_ACT_LAG_PREV)

    asm.lsl_imm(9, 25, 3)  # G * 8
    _emit_alloc_from_cursor(asm, 20, 9, CTX_P_FIRM_MULT)

    asm.lsl_imm(9, 24, 3)  # N * 8
    _emit_alloc_from_cursor(asm, 20, 9, CTX_P_W_OBS)
    _emit_alloc_from_cursor(asm, 20, 9, CTX_P_TMP_N)
    _emit_alloc_from_cursor(asm, 20, 9, CTX_P_PHI)

    asm.mul(9, 28, 28)
    asm.lsl_imm(9, 9, 3)
    _emit_alloc_from_cursor(asm, 20, 9, CTX_P_XTWX)

    asm.lsl_imm(9, 28, 3)
    _emit_alloc_from_cursor(asm, 20, 9, CTX_P_XTWY)
    _emit_alloc_from_cursor(asm, 20, 9, CTX_P_GAMMA)

    asm.ldr(9, 19, CTX_GRAM_STRIDE)
    asm.lsl_imm(9, 9, 3)
    _emit_alloc_from_cursor(asm, 20, 9, CTX_P_TRI_BUF)
    asm.ldr(10, 19, CTX_USE_FIRM_GRAM)
    asm.mul(9, 9, 25)
    asm.mul(9, 9, 10)  # 0 if unused, G*stride*8 if used
    _emit_alloc_from_cursor(asm, 20, 9, CTX_P_FIRM_GRAM)

    asm.movz(9, 512)
    _emit_alloc_from_cursor(asm, 20, 9, CTX_P_W_ACF)
    _emit_alloc_from_cursor(asm, 20, 9, CTX_P_SIMPLEX)
    _emit_alloc_from_cursor(asm, 20, 9, CTX_P_FVALS)
    _emit_alloc_from_cursor(asm, 20, 9, CTX_P_NM_WORK)
    _emit_alloc_from_cursor(asm, 20, 9, CTX_P_MAT4)
    _emit_alloc_from_cursor(asm, 20, 9, CTX_P_MATD)
    _emit_alloc_from_cursor(asm, 20, 9, CTX_P_BETA_TMP)

    asm.ldr(9, 19, CTX_OUT_BUF_LEN)
    _emit_alloc_from_cursor(asm, 20, 9, CTX_P_OUT_BUF)

    # =========================================================================
    # START COMPUTE-ONLY TIMER (CNTVCT_EL0)
    # =========================================================================
    asm.isb()
    asm.mrs_cntvct(9)
    asm.mrs_cntfrq(10)
    asm.str(9, 19, CTX_T_START)
    asm.str(10, 19, CTX_CNTFRQ)

    # Pre-pack Y_cur, lag_firm, X_cur, X_prev
    asm.ldr(9, 19, CTX_P_LAG_CUR)
    asm.ldr(10, 19, CTX_P_LAG_PREV)
    asm.ldr(11, 19, CTX_P_Y)
    asm.ldr(12, 19, CTX_P_Y_CUR)
    asm.ldr(13, 19, CTX_P_OBS_FIRM)
    asm.ldr(14, 19, CTX_P_LAG_FIRM)
    asm.movz(15, 0)
    pk_y = "_pk_y"
    pk_y_d = "_pk_y_d"
    asm.label(pk_y)
    asm.cmp(15, 26)
    asm.b_cond("hs", pk_y_d)
    asm.ldr_reg_lsl3(16, 9, 15)
    asm.ldr_d_reg_lsl3(0, 11, 16)
    asm.str_d_reg_lsl3(0, 12, 15)
    asm.ldr_reg_lsl3(17, 13, 16)
    asm.str_reg_lsl3(17, 14, 15)
    asm.add_imm(15, 15, 1)
    asm.b(pk_y)
    asm.label(pk_y_d)

    asm.ldr(11, 19, CTX_P_X_PROD)
    asm.ldr(12, 19, CTX_P_X_CUR)
    asm.ldr(13, 19, CTX_P_X_PREV)
    asm.movz(14, 0)
    pk_xj = "_pk_xj"
    pk_xj_d = "_pk_xj_d"
    asm.label(pk_xj)
    asm.cmp(14, 27)
    asm.b_cond("hs", pk_xj_d)
    asm.mul(15, 14, 24)
    asm.lsl_imm(15, 15, 3)
    asm.add(15, 11, 15)
    asm.mul(16, 14, 26)
    asm.lsl_imm(16, 16, 3)
    asm.add(17, 12, 16)
    asm.add(22, 13, 16)  # avoid Darwin reserved x18!
    asm.movz(20, 0)
    pk_xr = "_pk_xr"
    pk_xr_d = "_pk_xr_d"
    asm.label(pk_xr)
    asm.cmp(20, 26)
    asm.b_cond("hs", pk_xr_d)
    asm.ldr_reg_lsl3(21, 9, 20)
    asm.ldr_d_reg_lsl3(0, 15, 21)
    asm.str_d_reg_lsl3(0, 17, 20)
    asm.ldr_reg_lsl3(21, 10, 20)
    asm.ldr_d_reg_lsl3(0, 15, 21)
    asm.str_d_reg_lsl3(0, 22, 20)
    asm.add_imm(20, 20, 1)
    asm.b(pk_xr)
    asm.label(pk_xr_d)
    asm.add_imm(14, 14, 1)
    asm.b(pk_xj)
    asm.label(pk_xj_d)

    # Precompute per-firm Stage-1 Gram (XtX upper-tri + XtY) ONCE if enabled!
    asm.ldr(9, 19, CTX_USE_FIRM_GRAM)
    skip_fg_build = "_skip_fg_build"
    asm.cbz(9, skip_fg_build)

    # Zero entire firm_gram buffer
    asm.ldr(0, 19, CTX_P_FIRM_GRAM)
    asm.ldr(1, 19, CTX_GRAM_STRIDE)
    asm.mul(1, 1, 25)
    asm.bl("_zero_f64_neon")

    # Loop i = 0..N-1: accumulate x_i x_i' and x_i y_i into firm_gram[obs_firm[i]]
    asm.ldr(20, 19, CTX_P_X1)
    asm.ldr(21, 19, CTX_P_Y)
    asm.ldr(22, 19, CTX_P_OBS_FIRM)
    asm.ldr(23, 19, CTX_P_FIRM_GRAM)
    asm.ldr(17, 19, CTX_GRAM_STRIDE)
    # n_tri = stride - K1
    asm.sub(16, 17, 28)

    asm.movz(9, 0)  # i = 0..N-1
    fgb_i = "_fgb_i"
    fgb_i_d = "_fgb_i_d"
    asm.label(fgb_i)
    asm.cmp(9, 24)
    asm.b_cond("hs", fgb_i_d)
    asm.ldr_reg_lsl3(10, 22, 9)   # g = obs_firm[i]
    asm.mul(10, 10, 17)
    asm.add(10, 23, 10, shift_lsl=3)  # x10 = &firm_gram[g, 0]
    asm.ldr_d_reg_lsl3(2, 21, 9)  # d2 = Y[i]
    asm.add(15, 10, 16, shift_lsl=3)  # x15 = &firm_gram[g, n_tri] (XtY)

    asm.movz(11, 0)  # a = 0..K1-1
    asm.movz(12, 0)  # tri_idx = 0
    fgb_a = "_fgb_a"
    fgb_a_d = "_fgb_a_d"
    asm.label(fgb_a)
    asm.cmp(11, 28)
    asm.b_cond("hs", fgb_a_d)
    asm.mul(13, 11, 24)
    asm.add(13, 13, 9)
    asm.ldr_d_reg_lsl3(0, 20, 13)  # d0 = X1[a, i]
    # XtY[g, a] += d0 * Y[i]
    asm.ldr_d_reg_lsl3(3, 15, 11)
    asm.fmadd_d(3, 0, 2, 3)
    asm.str_d_reg_lsl3(3, 15, 11)

    asm.mov(14, 11)  # b = a..K1-1
    fgb_b = "_fgb_b"
    fgb_b_d = "_fgb_b_d"
    asm.label(fgb_b)
    asm.cmp(14, 28)
    asm.b_cond("hs", fgb_b_d)
    asm.mul(0, 14, 24)
    asm.add(0, 0, 9)
    asm.ldr_d_reg_lsl3(1, 20, 0)   # X1[b, i]
    asm.ldr_d_reg_lsl3(3, 10, 12)
    asm.fmadd_d(3, 0, 1, 3)
    asm.str_d_reg_lsl3(3, 10, 12)
    asm.add_imm(12, 12, 1)
    asm.add_imm(14, 14, 1)
    asm.b(fgb_b)
    asm.label(fgb_b_d)
    asm.add_imm(11, 11, 1)
    asm.b(fgb_a)
    asm.label(fgb_a_d)
    asm.add_imm(9, 9, 1)
    asm.b(fgb_i)
    asm.label(fgb_i_d)
    asm.label(skip_fg_build)

    # Full-sample setup: unit firm_mult, unit w_obs, unit w_lag, point cur_* -> full arrays!
    asm.ldr_d_lit(0, "_const_one")
    asm.ldr(9, 19, CTX_P_FIRM_MULT)
    asm.movz(10, 0)
    wu_f = "_wu_f"
    wu_f_d = "_wu_f_d"
    asm.label(wu_f)
    asm.cmp(10, 25)
    asm.b_cond("hs", wu_f_d)
    asm.str_d_reg_lsl3(0, 9, 10)
    asm.add_imm(10, 10, 1)
    asm.b(wu_f)
    asm.label(wu_f_d)

    asm.ldr(9, 19, CTX_P_W_OBS)
    asm.movz(10, 0)
    wu_o = "_wu_o"
    wu_o_d = "_wu_o_d"
    asm.label(wu_o)
    asm.cmp(10, 24)
    asm.b_cond("hs", wu_o_d)
    asm.str_d_reg_lsl3(0, 9, 10)
    asm.add_imm(10, 10, 1)
    asm.b(wu_o)
    asm.label(wu_o_d)

    asm.ldr(9, 19, CTX_P_W_LAG)
    asm.movz(10, 0)
    wu_l = "_wu_l"
    wu_l_d = "_wu_l_d"
    asm.label(wu_l)
    asm.cmp(10, 26)
    asm.b_cond("hs", wu_l_d)
    asm.str_d_reg_lsl3(0, 9, 10)
    asm.add_imm(10, 10, 1)
    asm.b(wu_l)
    asm.label(wu_l_d)

    asm.str(26, 19, CTX_CUR_N_LAG)
    asm.ldr(9, 19, CTX_P_X_CUR)
    asm.str(9, 19, CTX_P_CUR_X_CUR)
    asm.ldr(9, 19, CTX_P_X_PREV)
    asm.str(9, 19, CTX_P_CUR_X_PREV)
    asm.ldr(9, 19, CTX_P_Y_CUR)
    asm.str(9, 19, CTX_P_CUR_Y_CUR)
    asm.ldr(9, 19, CTX_P_Z)
    asm.str(9, 19, CTX_P_CUR_Z)
    asm.ldr(9, 19, CTX_P_W_LAG)
    asm.str(9, 19, CTX_P_CUR_W_LAG)
    asm.ldr(9, 19, CTX_P_LAG_CUR)
    asm.str(9, 19, CTX_P_CUR_LAG_CUR)
    asm.ldr(9, 19, CTX_P_LAG_PREV)
    asm.str(9, 19, CTX_P_CUR_LAG_PREV)

    asm.ucvtf_d_x(1, 26)
    asm.str_d(1, 19, CTX_W_TOT)

    # Run full-sample estimation!
    asm.bl("_run_single_est")

    # Populate output buffer fixed header + full-sample vectors
    asm.ldr(20, 19, CTX_P_OUT_BUF)
    asm.mov_imm64(9, MAGIC_OUT)
    asm.str(9, 20, 0)
    asm.ldr(9, 19, CTX_CUR_N_ITER)
    asm.str(9, 20, 24)
    asm.ldr_d(0, 19, CTX_CUR_Q_OBJ)
    asm.str_d(0, 20, 32)
    for ci in range(4):
        asm.ldr_d(0, 19, CTX_MARKOV_C + 8 * ci)
        asm.str_d(0, 20, 40 + 8 * ci)

    asm.add_imm(0, 20, 72)
    asm.ldr(1, 19, CTX_P_BETA_TMP)
    asm.mov(2, 27)
    asm.bl("_copy_f64_neon")

    # Default boot_se[0..D-1] = quiet NaN (undefined for B <= 1; overwritten when B >= 2)
    asm.add_imm(9, 20, 72)
    asm.add(9, 9, 27, shift_lsl=3)
    asm.mov_imm64(10, 0x7FF8000000000000)
    asm.movz(11, 0)
    nan_se_l = "_nan_se_l"
    nan_se_d = "_nan_se_d"
    asm.label(nan_se_l)
    asm.cmp(11, 27)
    asm.b_cond("hs", nan_se_d)
    asm.str_reg_lsl3(10, 9, 11)
    asm.add_imm(11, 11, 1)
    asm.b(nan_se_l)
    asm.label(nan_se_d)

    asm.add_imm(21, 20, 72)
    asm.add(21, 21, 27, shift_lsl=4)  # out_phi
    asm.mov(0, 21)
    asm.ldr(1, 19, CTX_P_PHI)
    asm.mov(2, 24)
    asm.bl("_copy_f64_neon")

    asm.add(22, 21, 24, shift_lsl=3)  # out_eps = Y - phi_hat
    asm.mov(0, 22)
    asm.ldr(1, 19, CTX_P_Y)
    asm.mov(2, 24)
    asm.bl("_copy_f64_neon")
    asm.ldr_d_lit(0, "_const_one")
    asm.fneg_d(0, 0)
    asm.mov(0, 22)
    asm.mov(1, 21)
    asm.mov(2, 24)
    asm.bl("_axpy_f64_neon")

    asm.add(23, 22, 24, shift_lsl=3)  # out_omega = phi_hat - X_prod * beta_hat
    asm.mov(0, 23)
    asm.mov(1, 21)
    asm.mov(2, 24)
    asm.bl("_copy_f64_neon")

    asm.movz(28, 0)
    om_j = "_om_j"
    om_j_d = "_om_j_d"
    asm.label(om_j)
    asm.cmp(28, 27)
    asm.b_cond("hs", om_j_d)
    asm.ldr(9, 19, CTX_P_BETA_TMP)
    asm.ldr_d_reg_lsl3(0, 9, 28)
    asm.fneg_d(0, 0)
    asm.mul(10, 28, 24)
    asm.lsl_imm(10, 10, 3)
    asm.mov(0, 23)
    asm.ldr(1, 19, CTX_P_X_PROD)
    asm.add(1, 1, 10)
    asm.mov(2, 24)
    asm.bl("_axpy_f64_neon")
    asm.add_imm(28, 28, 1)
    asm.b(om_j)
    asm.label(om_j_d)

    # =========================================================================
    # FIRM-CLUSTERED BLOCK BOOTSTRAP LOOP (b = 0 .. B-1) with Active-Row Compaction!
    # =========================================================================
    # Point cur_* to act_* buffers for bootstrap!
    asm.ldr(9, 19, CTX_P_ACT_X_CUR)
    asm.str(9, 19, CTX_P_CUR_X_CUR)
    asm.ldr(9, 19, CTX_P_ACT_X_PREV)
    asm.str(9, 19, CTX_P_CUR_X_PREV)
    asm.ldr(9, 19, CTX_P_ACT_Y_CUR)
    asm.str(9, 19, CTX_P_CUR_Y_CUR)
    asm.ldr(9, 19, CTX_P_ACT_Z)
    asm.str(9, 19, CTX_P_CUR_Z)
    asm.ldr(9, 19, CTX_P_ACT_W_LAG)
    asm.str(9, 19, CTX_P_CUR_W_LAG)
    asm.ldr(9, 19, CTX_P_ACT_LAG_CUR)
    asm.str(9, 19, CTX_P_CUR_LAG_CUR)
    asm.ldr(9, 19, CTX_P_ACT_LAG_PREV)
    asm.str(9, 19, CTX_P_CUR_LAG_PREV)

    asm.add(21, 23, 24, shift_lsl=3)  # x21 = &boot_betas[0]
    asm.ldr(22, 19, CTX_B)            # x22 = B
    asm.movz(23, 0)                   # x23 = b = 0
    boot_l = "_boot_loop"
    boot_d = "_boot_done"
    asm.label(boot_l)
    asm.cmp(23, 22)
    asm.b_cond("hs", boot_d)

    # Zero firm_mult[0..G-1]
    asm.ldr(0, 19, CTX_P_FIRM_MULT)
    asm.mov(1, 25)
    asm.bl("_zero_f64_neon")

    # Draw G firms via exact 64-bit SplitMix64
    asm.ldr(9, 19, CTX_SEED)
    asm.ldr(10, 19, CTX_P_FIRM_MULT)
    asm.mov_imm64(11, 0x9E3779B97F4A7C15)
    asm.mov_imm64(12, 0xBF58476D1CE4E5B9)
    asm.mov_imm64(13, 0x94D049BB133111EB)
    asm.ldr_d_lit(1, "_const_one")
    asm.mov(14, 25)
    sm_l = "_sm_loop"
    sm_d = "_sm_done"
    asm.label(sm_l)
    asm.cbz(14, sm_d)
    asm.add(9, 9, 11)
    asm.eor_reg_lsr(15, 9, 9, 30)
    asm.mul(15, 15, 12)
    asm.eor_reg_lsr(15, 15, 15, 27)
    asm.mul(15, 15, 13)
    asm.eor_reg_lsr(15, 15, 15, 31)
    asm.udiv(16, 15, 25)
    asm.msub(17, 16, 25, 15)
    asm.ldr_d_reg_lsl3(0, 10, 17)
    asm.fadd_d(0, 0, 1)
    asm.str_d_reg_lsl3(0, 10, 17)
    asm.sub_imm(14, 14, 1)
    asm.b(sm_l)
    asm.label(sm_d)
    asm.str(9, 19, CTX_SEED)

    # Expand w_obs ONLY if per-firm Gram is not active
    asm.ldr(9, 19, CTX_USE_FIRM_GRAM)
    skip_wo = "_skip_wo"
    asm.cbnz(9, skip_wo)
    asm.ldr(11, 19, CTX_P_OBS_FIRM)
    asm.ldr(12, 19, CTX_P_W_OBS)
    asm.movz(13, 0)
    ex_o = "_ex_o"
    ex_o_d = "_ex_o_d"
    asm.label(ex_o)
    asm.cmp(13, 24)
    asm.b_cond("hs", ex_o_d)
    asm.ldr_reg_lsl3(14, 11, 13)
    asm.ldr_d_reg_lsl3(0, 10, 14)
    asm.str_d_reg_lsl3(0, 12, 13)
    asm.add_imm(13, 13, 1)
    asm.b(ex_o)
    asm.label(ex_o_d)
    asm.label(skip_wo)

    # Compact active lag rows (w_lag[r] > 0) into act_* buffers!
    # Also accumulate w_tot and N_act!
    asm.ldr(11, 19, CTX_P_LAG_FIRM)
    asm.ldr(12, 19, CTX_P_ACT_W_LAG)
    asm.ldr(13, 19, CTX_P_Y_CUR)
    asm.ldr(14, 19, CTX_P_ACT_Y_CUR)
    asm.ldr(15, 19, CTX_P_LAG_CUR)
    asm.ldr(16, 19, CTX_P_ACT_LAG_CUR)
    asm.ldr(17, 19, CTX_P_LAG_PREV)
    asm.ldr(0, 19, CTX_P_ACT_LAG_PREV)
    asm.eor_v16b(1, 1, 1)  # d1 = w_tot
    asm.movz(1, 0)         # x1 = r = 0..N_lag-1
    asm.movz(2, 0)         # x2 = n_act = 0
    cmp_l = "_cmp_l"
    cmp_d = "_cmp_d"
    cmp_next = "_cmp_next"
    asm.label(cmp_l)
    asm.cmp(1, 26)
    asm.b_cond("hs", cmp_d)
    asm.ldr_reg_lsl3(3, 11, 1)   # firm_id
    asm.ldr_d_reg_lsl3(0, 10, 3) # w = firm_mult[firm_id]
    asm.fcmp_d_zero(0)
    asm.b_cond("eq", cmp_next)
    asm.str_d_reg_lsl3(0, 12, 2)
    asm.fadd_d(1, 1, 0)
    asm.ldr_d_reg_lsl3(2, 13, 1)
    asm.str_d_reg_lsl3(2, 14, 2)
    asm.ldr_reg_lsl3(3, 15, 1)
    asm.str_reg_lsl3(3, 16, 2)
    asm.ldr_reg_lsl3(3, 17, 1)
    asm.str_reg_lsl3(3, 0, 2)
    # Compact D columns of X_cur, X_prev, Z (stride = N_lag)
    asm.movz(4, 0)  # j = 0..D-1
    cmp_j = "_cmp_j"
    cmp_j_d = "_cmp_j_d"
    asm.label(cmp_j)
    asm.cmp(4, 27)
    asm.b_cond("hs", cmp_j_d)
    asm.mul(5, 4, 26)
    asm.add(6, 5, 1)  # src idx = j*N_lag + r
    asm.add(7, 5, 2)  # dst idx = j*N_lag + n_act
    asm.ldr(8, 19, CTX_P_X_CUR)
    asm.ldr_d_reg_lsl3(3, 8, 6)
    asm.ldr(8, 19, CTX_P_ACT_X_CUR)
    asm.str_d_reg_lsl3(3, 8, 7)
    asm.ldr(8, 19, CTX_P_X_PREV)
    asm.ldr_d_reg_lsl3(3, 8, 6)
    asm.ldr(8, 19, CTX_P_ACT_X_PREV)
    asm.str_d_reg_lsl3(3, 8, 7)
    asm.ldr(8, 19, CTX_P_Z)
    asm.ldr_d_reg_lsl3(3, 8, 6)
    asm.ldr(8, 19, CTX_P_ACT_Z)
    asm.str_d_reg_lsl3(3, 8, 7)
    asm.add_imm(4, 4, 1)
    asm.b(cmp_j)
    asm.label(cmp_j_d)
    asm.add_imm(2, 2, 1)
    asm.label(cmp_next)
    asm.add_imm(1, 1, 1)
    asm.b(cmp_l)
    asm.label(cmp_d)

    asm.str(2, 19, CTX_CUR_N_LAG)
    asm.str_d(1, 19, CTX_W_TOT)

    # Guard w_tot >= 4.0 and n_act >= 4
    asm.cmp_imm(2, 4)
    na_ok = "_na_ok"
    asm.b_cond("hs", na_ok)
    emit_exit(asm, 15)
    asm.label(na_ok)
    asm.ldr_d_lit(2, "_const_four")
    asm.fcmp_d(1, 2)
    wt_ok = "_wt_ok"
    asm.b_cond("ge", wt_ok)
    emit_exit(asm, 15)
    asm.label(wt_ok)

    # Estimate on bootstrap draw
    asm.bl("_run_single_est")

    # Store beta_tmp into boot_betas[b*D ..]
    asm.mul(9, 23, 27)
    asm.lsl_imm(9, 9, 3)
    asm.add(0, 21, 9)
    asm.ldr(1, 19, CTX_P_BETA_TMP)
    asm.mov(2, 27)
    asm.bl("_copy_f64_neon")

    asm.add_imm(23, 23, 1)
    asm.b(boot_l)
    asm.label(boot_d)

    # Bootstrap SEs (ddof = 1)
    se_done = "_se_done"
    asm.cmp_imm(22, 2)
    asm.b_cond("lo", se_done)

    asm.ucvtf_d_x(6, 22)
    asm.sub_imm(9, 22, 1)
    asm.ucvtf_d_x(7, 9)
    asm.add_imm(28, 20, 72)
    asm.add(28, 28, 27, shift_lsl=3)

    asm.movz(9, 0)
    se_j = "_se_j"
    asm.label(se_j)
    asm.cmp(9, 27)
    asm.b_cond("hs", se_done)
    asm.eor_v16b(0, 0, 0)
    asm.movz(10, 0)
    se_m = "_se_m"
    se_m_d = "_se_m_d"
    asm.label(se_m)
    asm.cmp(10, 22)
    asm.b_cond("hs", se_m_d)
    asm.mul(11, 10, 27)
    asm.add(11, 11, 9)
    asm.ldr_d_reg_lsl3(1, 21, 11)
    asm.fadd_d(0, 0, 1)
    asm.add_imm(10, 10, 1)
    asm.b(se_m)
    asm.label(se_m_d)
    asm.fdiv_d(2, 0, 6)

    asm.eor_v16b(0, 0, 0)
    asm.movz(10, 0)
    se_v = "_se_v"
    se_v_d = "_se_v_d"
    asm.label(se_v)
    asm.cmp(10, 22)
    asm.b_cond("hs", se_v_d)
    asm.mul(11, 10, 27)
    asm.add(11, 11, 9)
    asm.ldr_d_reg_lsl3(1, 21, 11)
    asm.fsub_d(1, 1, 2)
    asm.fmadd_d(0, 1, 1, 0)
    asm.add_imm(10, 10, 1)
    asm.b(se_v)
    asm.label(se_v_d)
    asm.fdiv_d(0, 0, 7)
    asm.fsqrt_d(0, 0)
    asm.str_d_reg_lsl3(0, 28, 9)
    asm.add_imm(9, 9, 1)
    asm.b(se_j)
    asm.label(se_done)

    # =========================================================================
    # STOP COMPUTE-ONLY TIMER (CNTVCT_EL0)
    # =========================================================================
    asm.isb()
    asm.mrs_cntvct(9)
    asm.str(9, 19, CTX_T_END)
    asm.ldr(10, 19, CTX_T_START)
    asm.sub(9, 9, 10)
    asm.str(9, 20, 8)
    asm.ldr(10, 19, CTX_CNTFRQ)
    asm.str(10, 20, 16)

    # Write output file
    asm.ldr(0, 19, CTX_OUT_PATH)
    asm.mov(1, 20)
    asm.ldr(2, 19, CTX_OUT_BUF_LEN)
    asm.bl("_write_file")

    # Print summary to stdout (zero libc!)
    emit_write_literal(asm, "_s_hdr", b"PRODFN_ARM64 Q_OBJ=")
    asm.ldr_d(0, 20, 32)
    asm.bl("_print_f64")
    emit_write_literal(asm, "_s_tks", b" TICKS=")
    asm.ldr(0, 20, 8)
    asm.bl("_print_u64")
    emit_write_literal(asm, "_s_frq", b" FREQ=")
    asm.ldr(0, 20, 16)
    asm.bl("_print_u64")
    emit_write_literal(asm, "_s_nl0", b"\n")

    asm.movz(23, 0)
    pr_l = "_pr_beta"
    pr_d = "_pr_beta_d"
    asm.label(pr_l)
    asm.cmp(23, 27)
    asm.b_cond("hs", pr_d)
    emit_write_literal(asm, "_s_b", b"BETA_")
    asm.mov(0, 23)
    asm.bl("_print_u64")
    emit_write_literal(asm, "_s_eq", b"=")
    asm.add_imm(9, 20, 72)
    asm.ldr_d_reg_lsl3(0, 9, 23)
    asm.bl("_print_f64")
    emit_write_literal(asm, "_s_se", b" SE=")
    asm.add_imm(9, 20, 72)
    asm.add(9, 9, 27, shift_lsl=3)
    asm.ldr_d_reg_lsl3(0, 9, 23)
    asm.bl("_print_f64")
    emit_write_literal(asm, "_s_nl1", b"\n")
    asm.add_imm(23, 23, 1)
    asm.b(pr_l)
    asm.label(pr_d)

    emit_exit(asm, 0)

    # =========================================================================
    # SUBROUTINES
    # =========================================================================
    _emit_check_f64_array_finite(asm)
    _emit_dot_f64_neon(asm)
    _emit_vmul_f64_neon(asm)
    _emit_axpy_f64_neon(asm)
    _emit_zero_f64_neon(asm)
    _emit_copy_f64_neon(asm)
    _emit_solve_gepp(asm)
    _emit_eval_stage2_obj(asm)
    _emit_nelder_mead(asm)
    _emit_run_single_estimation(asm)
    emit_open_lseek_mmap_ro_subroutine(asm)
    emit_write_file_subroutine(asm)
    emit_print_f64_subroutine(asm)
    emit_print_u64_subroutine(asm)

    machine_bytes, code_len = asm.assemble()
    target = out_path or (ROOT / "dist" / "prodfn_arm64")
    meta = emit_macho_arm64(machine_bytes, code_len, target, identifier="prodfn_arm64")
    return meta


if __name__ == "__main__":
    info = build_prodfn_arm64()
    print(
        f"Built {info['binary']}: {info['total_bytes']} B total, "
        f"{info['code_bytes']} B code ({info['instruction_count']} insns), "
        f"{info['rodata_bytes']} B rodata, sha256={info['sha256'][:16]}..."
    )
