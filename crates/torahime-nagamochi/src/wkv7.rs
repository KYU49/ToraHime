//! Hand-optimized L1-cache-resident WKV-7 recurrence kernel (generalized delta rule).
//!
//! Per head state `S` is `[64, 64]` f32 = 16 KB, which stays completely resident in L1d cache.
//! Single-token fused update computes:
//!   1. `s_k[i] = dot(S[i, :], -kk)`
//!   2. `S[i, j] = S[i, j] * decay[j] + s_k[i] * (kk[j] * a[j]) + v[i] * k_mod[j]`
//!      simultaneously accumulating `y[i] = dot(S[i, :], r)` in the SAME cache pass!

#[inline]
pub fn wkv7_step_head_scalar(
    state: &mut [f32], // [N * N] row-major (value, key)
    n: usize,
    r: &[f32],
    w_log: &[f32],
    k_mod: &[f32],
    v: &[f32],
    kk: &[f32],
    a: &[f32],
    out: &mut [f32],
) {
    let mut decay = [0.0f32; 128];
    let mut kka = [0.0f32; 128];
    for j in 0..n {
        decay[j] = w_log[j].exp();
        kka[j] = kk[j] * a[j];
    }

    for i in 0..n {
        let row = &mut state[i * n..(i + 1) * n];
        // Pass 1: s_k = -dot(row, kk)
        let mut sk = 0.0f32;
        for j in 0..n {
            sk -= row[j] * kk[j];
        }
        let vi = v[i];
        // Pass 2: fused state update + output dot product `out[i] = dot(new_row, r)`
        let mut yi = 0.0f32;
        for j in 0..n {
            let nv = row[j] * decay[j] + sk * kka[j] + vi * k_mod[j];
            row[j] = nv;
            yi += nv * r[j];
        }
        out[i] = yi;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn wkv7_step_head_avx2(
    state: &mut [f32],
    n: usize,
    r: &[f32],
    w_log: &[f32],
    k_mod: &[f32],
    v: &[f32],
    kk: &[f32],
    a: &[f32],
    out: &mut [f32],
) {
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn hsum(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let s4 = _mm_add_ps(lo, hi);
        let s2 = _mm_add_ps(s4, _mm_movehdup_ps(s4));
        _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(s2, s2)))
    }

    let mut decay = [0.0f32; 128];
    let mut kka = [0.0f32; 128];
    for j in 0..n {
        decay[j] = w_log[j].exp();
        kka[j] = kk[j] * a[j];
    }

    // Fast specialization for head_dim == 64 (8 AVX2 registers = entire row fits in YMM0..YMM7!)
    if n == 64 {
        let d0 = _mm256_loadu_ps(decay.as_ptr());
        let d1 = _mm256_loadu_ps(decay.as_ptr().add(8));
        let d2 = _mm256_loadu_ps(decay.as_ptr().add(16));
        let d3 = _mm256_loadu_ps(decay.as_ptr().add(24));
        let d4 = _mm256_loadu_ps(decay.as_ptr().add(32));
        let d5 = _mm256_loadu_ps(decay.as_ptr().add(40));
        let d6 = _mm256_loadu_ps(decay.as_ptr().add(48));
        let d7 = _mm256_loadu_ps(decay.as_ptr().add(56));

        let b0 = _mm256_loadu_ps(kka.as_ptr());
        let b1 = _mm256_loadu_ps(kka.as_ptr().add(8));
        let b2 = _mm256_loadu_ps(kka.as_ptr().add(16));
        let b3 = _mm256_loadu_ps(kka.as_ptr().add(24));
        let b4 = _mm256_loadu_ps(kka.as_ptr().add(32));
        let b5 = _mm256_loadu_ps(kka.as_ptr().add(40));
        let b6 = _mm256_loadu_ps(kka.as_ptr().add(48));
        let b7 = _mm256_loadu_ps(kka.as_ptr().add(56));

        let k0 = _mm256_loadu_ps(kk.as_ptr());
        let k1 = _mm256_loadu_ps(kk.as_ptr().add(8));
        let k2 = _mm256_loadu_ps(kk.as_ptr().add(16));
        let k3 = _mm256_loadu_ps(kk.as_ptr().add(24));
        let k4 = _mm256_loadu_ps(kk.as_ptr().add(32));
        let k5 = _mm256_loadu_ps(kk.as_ptr().add(40));
        let k6 = _mm256_loadu_ps(kk.as_ptr().add(48));
        let k7 = _mm256_loadu_ps(kk.as_ptr().add(56));

        let m0 = _mm256_loadu_ps(k_mod.as_ptr());
        let m1 = _mm256_loadu_ps(k_mod.as_ptr().add(8));
        let m2 = _mm256_loadu_ps(k_mod.as_ptr().add(16));
        let m3 = _mm256_loadu_ps(k_mod.as_ptr().add(24));
        let m4 = _mm256_loadu_ps(k_mod.as_ptr().add(32));
        let m5 = _mm256_loadu_ps(k_mod.as_ptr().add(40));
        let m6 = _mm256_loadu_ps(k_mod.as_ptr().add(48));
        let m7 = _mm256_loadu_ps(k_mod.as_ptr().add(56));

        let r0 = _mm256_loadu_ps(r.as_ptr());
        let r1 = _mm256_loadu_ps(r.as_ptr().add(8));
        let r2 = _mm256_loadu_ps(r.as_ptr().add(16));
        let r3 = _mm256_loadu_ps(r.as_ptr().add(24));
        let r4 = _mm256_loadu_ps(r.as_ptr().add(32));
        let r5 = _mm256_loadu_ps(r.as_ptr().add(40));
        let r6 = _mm256_loadu_ps(r.as_ptr().add(48));
        let r7 = _mm256_loadu_ps(r.as_ptr().add(56));

        // Each state row stays in registers across pass 1 and pass 2 — ZERO double L1 load!
        for i in 0..64 {
            let rp = state.as_mut_ptr().add(i * 64);
            let s0 = _mm256_loadu_ps(rp);
            let s1 = _mm256_loadu_ps(rp.add(8));
            let s2 = _mm256_loadu_ps(rp.add(16));
            let s3 = _mm256_loadu_ps(rp.add(24));
            let s4 = _mm256_loadu_ps(rp.add(32));
            let s5 = _mm256_loadu_ps(rp.add(40));
            let s6 = _mm256_loadu_ps(rp.add(48));
            let s7 = _mm256_loadu_ps(rp.add(56));

            let mut sk_v = _mm256_mul_ps(s0, k0);
            sk_v = _mm256_fmadd_ps(s1, k1, sk_v);
            sk_v = _mm256_fmadd_ps(s2, k2, sk_v);
            sk_v = _mm256_fmadd_ps(s3, k3, sk_v);
            sk_v = _mm256_fmadd_ps(s4, k4, sk_v);
            sk_v = _mm256_fmadd_ps(s5, k5, sk_v);
            sk_v = _mm256_fmadd_ps(s6, k6, sk_v);
            sk_v = _mm256_fmadd_ps(s7, k7, sk_v);
            let sk = _mm256_set1_ps(-hsum(sk_v));
            let vi = _mm256_set1_ps(*v.get_unchecked(i));

            let n0 = _mm256_fmadd_ps(vi, m0, _mm256_fmadd_ps(sk, b0, _mm256_mul_ps(s0, d0)));
            let n1 = _mm256_fmadd_ps(vi, m1, _mm256_fmadd_ps(sk, b1, _mm256_mul_ps(s1, d1)));
            let n2 = _mm256_fmadd_ps(vi, m2, _mm256_fmadd_ps(sk, b2, _mm256_mul_ps(s2, d2)));
            let n3 = _mm256_fmadd_ps(vi, m3, _mm256_fmadd_ps(sk, b3, _mm256_mul_ps(s3, d3)));
            let n4 = _mm256_fmadd_ps(vi, m4, _mm256_fmadd_ps(sk, b4, _mm256_mul_ps(s4, d4)));
            let n5 = _mm256_fmadd_ps(vi, m5, _mm256_fmadd_ps(sk, b5, _mm256_mul_ps(s5, d5)));
            let n6 = _mm256_fmadd_ps(vi, m6, _mm256_fmadd_ps(sk, b6, _mm256_mul_ps(s6, d6)));
            let n7 = _mm256_fmadd_ps(vi, m7, _mm256_fmadd_ps(sk, b7, _mm256_mul_ps(s7, d7)));

            _mm256_storeu_ps(rp, n0);
            _mm256_storeu_ps(rp.add(8), n1);
            _mm256_storeu_ps(rp.add(16), n2);
            _mm256_storeu_ps(rp.add(24), n3);
            _mm256_storeu_ps(rp.add(32), n4);
            _mm256_storeu_ps(rp.add(40), n5);
            _mm256_storeu_ps(rp.add(48), n6);
            _mm256_storeu_ps(rp.add(56), n7);

            let mut yv = _mm256_mul_ps(n0, r0);
            yv = _mm256_fmadd_ps(n1, r1, yv);
            yv = _mm256_fmadd_ps(n2, r2, yv);
            yv = _mm256_fmadd_ps(n3, r3, yv);
            yv = _mm256_fmadd_ps(n4, r4, yv);
            yv = _mm256_fmadd_ps(n5, r5, yv);
            yv = _mm256_fmadd_ps(n6, r6, yv);
            yv = _mm256_fmadd_ps(n7, r7, yv);
            *out.get_unchecked_mut(i) = hsum(yv);
        }
        return;
    }

    wkv7_step_head_scalar(state, n, r, w_log, k_mod, v, kk, a, out);
}

#[cfg(target_arch = "aarch64")]
unsafe fn wkv7_step_head_neon(
    state: &mut [f32],
    n: usize,
    r: &[f32],
    w_log: &[f32],
    k_mod: &[f32],
    v: &[f32],
    kk: &[f32],
    a: &[f32],
    out: &mut [f32],
) {
    use std::arch::aarch64::*;
    let mut decay = [0.0f32; 128];
    let mut kka = [0.0f32; 128];
    for j in 0..n {
        decay[j] = w_log[j].exp();
        kka[j] = kk[j] * a[j];
    }

    // Single-pass specialization for head_dim == 64: keeps all 16 float32x4_t row lanes live in
    // registers across pass 1 and pass 2 (zero double L1 load!).
    if n == 64 {
        macro_rules! load16 {
            ($ptr:expr) => {
                [
                    vld1q_f32($ptr),
                    vld1q_f32($ptr.add(4)),
                    vld1q_f32($ptr.add(8)),
                    vld1q_f32($ptr.add(12)),
                    vld1q_f32($ptr.add(16)),
                    vld1q_f32($ptr.add(20)),
                    vld1q_f32($ptr.add(24)),
                    vld1q_f32($ptr.add(28)),
                    vld1q_f32($ptr.add(32)),
                    vld1q_f32($ptr.add(36)),
                    vld1q_f32($ptr.add(40)),
                    vld1q_f32($ptr.add(44)),
                    vld1q_f32($ptr.add(48)),
                    vld1q_f32($ptr.add(52)),
                    vld1q_f32($ptr.add(56)),
                    vld1q_f32($ptr.add(60)),
                ]
            };
        }
        let d = load16!(decay.as_ptr());
        let b = load16!(kka.as_ptr());
        let kv = load16!(kk.as_ptr());
        let km = load16!(k_mod.as_ptr());
        let rv = load16!(r.as_ptr());

        for i in 0..64 {
            let rp = state.as_mut_ptr().add(i * 64);
            let s = load16!(rp);

            let mut sk0 = vmulq_f32(s[0], kv[0]);
            let mut sk1 = vmulq_f32(s[1], kv[1]);
            let mut sk2 = vmulq_f32(s[2], kv[2]);
            let mut sk3 = vmulq_f32(s[3], kv[3]);
            sk0 = vfmaq_f32(sk0, s[4], kv[4]);
            sk1 = vfmaq_f32(sk1, s[5], kv[5]);
            sk2 = vfmaq_f32(sk2, s[6], kv[6]);
            sk3 = vfmaq_f32(sk3, s[7], kv[7]);
            sk0 = vfmaq_f32(sk0, s[8], kv[8]);
            sk1 = vfmaq_f32(sk1, s[9], kv[9]);
            sk2 = vfmaq_f32(sk2, s[10], kv[10]);
            sk3 = vfmaq_f32(sk3, s[11], kv[11]);
            sk0 = vfmaq_f32(sk0, s[12], kv[12]);
            sk1 = vfmaq_f32(sk1, s[13], kv[13]);
            sk2 = vfmaq_f32(sk2, s[14], kv[14]);
            sk3 = vfmaq_f32(sk3, s[15], kv[15]);
            let sk = vdupq_n_f32(-vaddvq_f32(vaddq_f32(vaddq_f32(sk0, sk1), vaddq_f32(sk2, sk3))));
            let vi = vdupq_n_f32(*v.get_unchecked(i));

            let mut y0 = vdupq_n_f32(0.0);
            let mut y1 = vdupq_n_f32(0.0);
            let mut y2 = vdupq_n_f32(0.0);
            let mut y3 = vdupq_n_f32(0.0);
            macro_rules! upd4 {
                ($idx:expr, $yacc:expr) => {{
                    let nv = vfmaq_f32(vfmaq_f32(vmulq_f32(s[$idx], d[$idx]), sk, b[$idx]), vi, km[$idx]);
                    vst1q_f32(rp.add($idx * 4), nv);
                    $yacc = vfmaq_f32($yacc, nv, rv[$idx]);
                }};
            }
            upd4!(0, y0);
            upd4!(1, y1);
            upd4!(2, y2);
            upd4!(3, y3);
            upd4!(4, y0);
            upd4!(5, y1);
            upd4!(6, y2);
            upd4!(7, y3);
            upd4!(8, y0);
            upd4!(9, y1);
            upd4!(10, y2);
            upd4!(11, y3);
            upd4!(12, y0);
            upd4!(13, y1);
            upd4!(14, y2);
            upd4!(15, y3);
            *out.get_unchecked_mut(i) = vaddvq_f32(vaddq_f32(vaddq_f32(y0, y1), vaddq_f32(y2, y3)));
        }
        return;
    }

    for i in 0..n {
        let rp = state.as_mut_ptr().add(i * n);
        let mut sk_v = vdupq_n_f32(0.0);
        let mut j = 0usize;
        while j + 4 <= n {
            sk_v = vfmaq_f32(sk_v, vld1q_f32(rp.add(j)), vld1q_f32(kk.as_ptr().add(j)));
            j += 4;
        }
        let mut sk = -vaddvq_f32(sk_v);
        while j < n {
            sk -= *rp.add(j) * *kk.get_unchecked(j);
            j += 1;
        }
        let sk_vec = vdupq_n_f32(sk);
        let vi_vec = vdupq_n_f32(*v.get_unchecked(i));
        let mut y_v = vdupq_n_f32(0.0);
        j = 0;
        while j + 4 <= n {
            let s = vld1q_f32(rp.add(j));
            let d = vld1q_f32(decay.as_ptr().add(j));
            let b = vld1q_f32(kka.as_ptr().add(j));
            let km = vld1q_f32(k_mod.as_ptr().add(j));
            let rv = vld1q_f32(r.as_ptr().add(j));
            let nv = vfmaq_f32(vfmaq_f32(vmulq_f32(s, d), sk_vec, b), vi_vec, km);
            vst1q_f32(rp.add(j), nv);
            y_v = vfmaq_f32(y_v, nv, rv);
            j += 4;
        }
        let mut yi = vaddvq_f32(y_v);
        while j < n {
            let nv = *rp.add(j) * decay[j] + sk * kka[j] + *v.get_unchecked(i) * *k_mod.get_unchecked(j);
            *rp.add(j) = nv;
            yi += nv * *r.get_unchecked(j);
            j += 1;
        }
        *out.get_unchecked_mut(i) = yi;
    }
}

/// Dispatches the single-token WKV-7 state update across all `heads`.
#[allow(clippy::too_many_arguments)]
pub fn wkv7_step_all_heads(
    wkv_state: &mut [f32],
    heads: usize,
    head_dim: usize,
    r: &[f32],
    w_log: &[f32],
    k_mod: &[f32],
    v: &[f32],
    kk: &[f32],
    a: &[f32],
    out: &mut [f32],
) {
    let mat_len = head_dim * head_dim;
    for h in 0..heads {
        let s_off = h * mat_len;
        let v_off = h * head_dim;
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                wkv7_step_head_avx2(
                    &mut wkv_state[s_off..s_off + mat_len],
                    head_dim,
                    &r[v_off..v_off + head_dim],
                    &w_log[v_off..v_off + head_dim],
                    &k_mod[v_off..v_off + head_dim],
                    &v[v_off..v_off + head_dim],
                    &kk[v_off..v_off + head_dim],
                    &a[v_off..v_off + head_dim],
                    &mut out[v_off..v_off + head_dim],
                );
            }
            continue;
        }
        #[cfg(target_arch = "aarch64")]
        {
            unsafe {
                wkv7_step_head_neon(
                    &mut wkv_state[s_off..s_off + mat_len],
                    head_dim,
                    &r[v_off..v_off + head_dim],
                    &w_log[v_off..v_off + head_dim],
                    &k_mod[v_off..v_off + head_dim],
                    &v[v_off..v_off + head_dim],
                    &kk[v_off..v_off + head_dim],
                    &a[v_off..v_off + head_dim],
                    &mut out[v_off..v_off + head_dim],
                );
            }
            continue;
        }
        #[allow(unreachable_code)]
        wkv7_step_head_scalar(
            &mut wkv_state[s_off..s_off + mat_len],
            head_dim,
            &r[v_off..v_off + head_dim],
            &w_log[v_off..v_off + head_dim],
            &k_mod[v_off..v_off + head_dim],
            &v[v_off..v_off + head_dim],
            &kk[v_off..v_off + head_dim],
            &a[v_off..v_off + head_dim],
            &mut out[v_off..v_off + head_dim],
        );
    }
}
