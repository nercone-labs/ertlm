//! Chunkwise Gated DeltaNet on Apple Silicon. For a chunk starting at S,
//! solve for all its updates U in one lower triangular system, then apply
//! them to the queries and advance S. Storage is independent of prompt length.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
use super::blas::{Transpose, product, solve};
use super::{DeltaNetInput, HostBackend, Ops};

pub(super) fn head(
    input: &DeltaNetInput<'_, HostBackend>,
    qkv: &[f32],
    h: usize,
    s: &mut [f32],
    out: &mut [f32],
    _exact: bool,
) {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if !_exact && prefill(input, qkv, h, s, out) {
        return;
    }
    let shape = input.shape;
    let (dk, dv, hv, hk) = (shape.key_dim, shape.value_dim, shape.value_heads, shape.key_heads);
    let (alpha, beta, a, dt_bias) = (input.alpha, input.beta, input.a, input.dt_bias);
    let channels = shape.channels();
    let n = input.n;
    let kh: usize = h % hk;
    let mut local = [0.0; 128];
    let mut heap;
    let memory = if dv <= local.len() {
        &mut local[..dv]
    } else {
        heap = vec![0.0; dv];
        heap.as_mut_slice()
    };
    for t in 0..n {
        let row: &[f32] = &qkv[t * channels..(t + 1) * channels];
        let q: &[f32] = &row[kh * dk..(kh + 1) * dk];
        let key: &[f32] = &row[(hk + kh) * dk..(hk + kh + 1) * dk];
        let v: &[f32] = &row[2 * hk * dk + h * dv..2 * hk * dk + (h + 1) * dv];
        let g: f32 = a[h] * Ops::softplus(alpha[t * hv + h] + dt_bias[h]);
        let decay: f32 = g.exp();
        let b: f32 = Ops::sigmoid(beta[t * hv + h]);
        if dv == 128 {
            let dst = &mut out[t * dv..(t + 1) * dv];
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 is available. The recurrence uses checked slices.
                unsafe { step_avx2(s, q, key, v, decay, b, dst) };
                continue;
            }
            step(s, q, key, v, decay, b, dst);
            continue;
        }
        memory.fill(0.0);
        for (state_row, key) in s.chunks_exact_mut(dv).zip(key) {
            for (value, accumulated) in state_row.iter_mut().zip(&mut *memory) {
                *value *= decay;
                *accumulated += key * *value;
            }
        }
        for (m, value) in memory.iter_mut().zip(v) {
            *m = (value - *m) * b;
        }
        let o: &mut [f32] = &mut out[t * dv..(t + 1) * dv];
        o.fill(0.0);
        for ((state_row, key), query) in s.chunks_exact_mut(dv).zip(key).zip(q) {
            for ((value, memory), result) in state_row.iter_mut().zip(&*memory).zip(&mut *o) {
                *value += key * memory;
                *result += query * *value;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn step_avx2(s: &mut [f32], q: &[f32], key: &[f32], v: &[f32], decay: f32, b: f32, out: &mut [f32]) {
    step(s, q, key, v, decay, b, out);
}

#[inline(always)]
fn step(s: &mut [f32], q: &[f32], key: &[f32], v: &[f32], decay: f32, b: f32, out: &mut [f32]) {
    // Keep each partial sum in registers across key rows. Two halves
    // fit the NEON register file and preserve the order within each sum.
    const WIDTH: usize = if cfg!(target_arch = "aarch64") { 64 } else { 128 };
    let state = s.as_chunks_mut::<128>().0;
    for first in (0..128).step_by(WIDTH) {
        let mut memory = [0.0; WIDTH];
        for (row, k) in state.iter_mut().zip(key) {
            let part = &mut row[first..first + WIDTH];
            for i in 0..WIDTH {
                part[i] *= decay;
                memory[i] += k * part[i];
            }
        }
        for (m, x) in memory.iter_mut().zip(&v[first..]) {
            *m = (x - *m) * b;
        }
        let mut result = [0.0; WIDTH];
        for ((row, k), query) in state.iter_mut().zip(key).zip(q) {
            let part = &mut row[first..first + WIDTH];
            for i in 0..WIDTH {
                part[i] += k * memory[i];
                result[i] += query * part[i];
            }
        }
        out[first..first + WIDTH].copy_from_slice(&result);
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn prefill(input: &DeltaNetInput<'_, HostBackend>, qkv: &[f32], h: usize, state: &mut [f32], out: &mut [f32]) -> bool {
    const D: usize = 128;
    const TILE: usize = 64;
    let s = input.shape;
    if input.n < 64 || s.key_dim != D || s.value_dim != D {
        return false;
    }
    let hk = s.key_heads;
    let hv = s.value_heads;
    let channels = s.channels();
    let q = (h % hk) * D;
    let k = q + hk * D;
    let v = (2 * hk + h) * D;
    // Publish only after all chunks succeed. Nonfinite arithmetic takes the
    // original recurrence with its original state and token dependencies.
    const SCRATCH: usize = D * D + 5 * TILE * D + 2 * TILE * TILE;
    let mut scratch = Vec::new();
    if scratch.try_reserve_exact(SCRATCH).is_err() {
        return false;
    }
    scratch.resize(SCRATCH, 0.0);
    let (memory, rest) = scratch.split_at_mut(D * D);
    let (kq, rest) = rest.split_at_mut(2 * TILE * D);
    let (hist, rest) = rest.split_at_mut(2 * TILE * D);
    let (scores, updates) = rest.split_at_mut(2 * TILE * TILE);
    memory.copy_from_slice(state);
    let mut decay = [0.0; TILE];
    for (chunk, y) in out.chunks_mut(TILE * D).enumerate() {
        let m = y.len() / D;
        let first = chunk * TILE;
        let kq = &mut kq[..2 * m * D];
        let hist = &mut hist[..2 * m * D];
        let scores = &mut scores[..2 * m * m];
        let u = &mut updates[..m * D];
        for (t, g) in decay[..m].iter_mut().enumerate() {
            let row = &qkv[(first + t) * channels..][..channels];
            kq[t * D..][..D].copy_from_slice(&row[k..k + D]);
            kq[(t + m) * D..][..D].copy_from_slice(&row[q..q + D]);
            u[t * D..][..D].copy_from_slice(&row[v..v + D]);
            *g = (input.a[h] * Ops::softplus(input.alpha[(first + t) * hv + h] + input.dt_bias[h])).exp();
        }
        product(kq, memory, hist, D, Transpose::Neither, 0.0);
        product(kq, &kq[..m * D], scores, D, Transpose::Right, 0.0);
        let (kk, qk) = scores.split_at_mut(m * m);
        for t in 0..m {
            let b = Ops::sigmoid(input.beta[(first + t) * hv + h]);
            // Contribution from update j to row t decays by g[j+1] ... g[t].
            // Form the suffix products directly, including when a decay is zero.
            let mut r = 1.0;
            for j in (0..=t).rev() {
                kk[t * m + j] *= b * r;
                qk[t * m + j] *= r;
                r *= decay[j];
            }
            qk[t * m + t + 1..(t + 1) * m].fill(0.0);
            for ((u, k), (o, q)) in u[t * D..][..D]
                .iter_mut()
                .zip(&hist[t * D..][..D])
                .zip(y[t * D..][..D].iter_mut().zip(&hist[(m + t) * D..][..D]))
            {
                *u = b * (*u - r * k);
                *o = r * q;
            }
        }
        // U_t = beta_t (V_t - K_t g_t S_{t-1}). The diagonal is implicit.
        solve(kk, u, m);
        product(qk, u, y, m, Transpose::Neither, 1.0);
        let keys = &mut kq[..m * D];
        let mut r = 1.0;
        for (key, g) in keys.as_chunks_mut::<D>().0.iter_mut().zip(&decay[..m]).rev() {
            for x in key {
                *x *= r;
            }
            r *= g;
        }
        product(keys, u, memory, m, Transpose::Left, r);
    }
    if !memory.iter().chain(out.iter()).all(|x| x.is_finite()) {
        return false;
    }
    state.copy_from_slice(memory);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::Backend;
    use crate::host::kernels::HostKernels;
    use crate::operands::{DeltaNetShape, GateActivation};

    fn close(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert!((x - y).abs() <= 5e-5 * (1.0 + y.abs()), "index {i}: {x} vs {y}");
        }
    }

    #[test]
    fn chunks_match_recurrence_with_prefix_tail_and_zero_decay() {
        let fast = HostBackend::new(HostKernels::new(2));
        let reference = HostBackend::new(HostKernels::new(2).exact(true));
        for gate in [GateActivation::SiLU, GateActivation::Sigmoid] {
            let shape = DeltaNetShape {
                key_heads: 2,
                value_heads: 4,
                key_dim: 128,
                value_dim: 128,
                conv_kernel: 4,
                eps: 1e-6,
                gate,
            };
            let mut a = fast.recurrent_state(&shape).unwrap();
            let mut b = a.clone();
            let mut seed = 177_u32;
            let mut values = |n: usize| -> Vec<f32> {
                (0..n)
                    .map(|_| {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        seed as i32 as f32 / 2147483648.0
                    })
                    .collect()
            };
            let conv = values(shape.conv_kernel * shape.channels());
            for n in [5, 11, 12, 64, 131, 1] {
                let qkv = values(n * shape.channels());
                let z = values(n * 512);
                let mut alpha = values(n * 4);
                let beta = values(n * 4);
                if n > 64 {
                    alpha[64 * 4 + 2] = 1000.0;
                }
                let norm = vec![1.0; 128];
                let rates = vec![-0.001, -0.1, -1.0, -2.0];
                let bias = vec![-1.0; 4];
                let inputs = || DeltaNetInput {
                    shape,
                    n,
                    qkv: &qkv,
                    z: &z,
                    alpha: &alpha,
                    beta: &beta,
                    conv: &conv,
                    a: &rates,
                    dt_bias: &bias,
                    norm: &norm,
                };
                let mut actual = vec![0.0; z.len()];
                let mut expected = actual.clone();
                fast.delta_net(inputs(), &mut a, &mut actual).unwrap();
                reference.delta_net(inputs(), &mut b, &mut expected).unwrap();
                #[cfg(target_arch = "x86_64")]
                {
                    assert_eq!(actual, expected);
                    assert_eq!(a.state, b.state);
                }
                close(&actual, &expected);
                close(&a.state, &b.state);
                assert_eq!(a.conv, b.conv);
            }
        }
    }
}

#[cfg(all(test, target_os = "macos", target_arch = "aarch64"))]
#[test]
fn a_nonfinite_last_value_cannot_poison_earlier_outputs() {
    use crate::operands::{DeltaNetShape, GateActivation};
    let shape = DeltaNetShape {
        key_heads: 1,
        value_heads: 1,
        key_dim: 128,
        value_dim: 128,
        conv_kernel: 1,
        eps: 1e-6,
        gate: GateActivation::SiLU,
    };
    let n = 65;
    let mut qkv = vec![0.01; shape.channels() * n];
    *qkv.last_mut().unwrap() = f32::NAN;
    let input = DeltaNetInput {
        shape,
        n,
        qkv: &qkv,
        z: &vec![0.0; n * 128],
        alpha: &vec![0.0; n],
        beta: &vec![0.0; n],
        a: &vec![-1.0],
        dt_bias: &vec![0.0],
        conv: &vec![1.0; shape.channels()],
        norm: &vec![1.0; 128],
    };
    let mut actual = vec![0.0; 128 * n];
    let mut expected = actual.clone();
    let mut state = vec![0.25; 128 * 128];
    let mut reference = state.clone();
    assert!(!prefill(&input, &qkv, 0, &mut state, &mut actual));
    assert_eq!(state, reference);
    head(&input, &qkv, 0, &mut state, &mut actual, false);
    head(&input, &qkv, 0, &mut reference, &mut expected, true);
    assert_eq!(&actual[..64 * 128], &expected[..64 * 128]);
    assert!(actual.last().unwrap().is_nan());
}
