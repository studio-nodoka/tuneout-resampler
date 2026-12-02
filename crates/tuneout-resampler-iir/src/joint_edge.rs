//! Finite physical edge correction, evaluated only during plan setup.
use crate::complex::{Wide as W, WideComplex as WC};
#[path = "downsampling_edge_coefficients.rs"]
mod downsampling;
#[path = "upsampling_edge_coefficients.rs"]
mod upsampling;
const SUPPORT: f64 = 13230.;

#[derive(Clone, Copy)]
pub(crate) enum Edge {
    Downsample,
    Upsample,
}

impl Edge {
    pub(crate) fn for_rates(input: u32, output: u32) -> Self {
        if input > output {
            Self::Downsample
        } else {
            Self::Upsample
        }
    }

    fn row(self, t: f64) -> (f64, &'static [(f64, f64)]) {
        let rows = match self {
            Self::Downsample => &downsampling::ROWS,
            Self::Upsample => &upsampling::ROWS,
        };
        let position = t / (SUPPORT / rows.len() as f64);
        let index = (position as usize).min(rows.len() - 1);
        (2. * (position - index as f64) - 1., &rows[index])
    }
}

// Evaluate independent lags in lanes. Each lane follows the scalar Clenshaw
// recurrence in the same order, including both parts of every Wide product.
#[inline(always)]
fn clenshaw<const N: usize>(x: [f64; N], row: &[(f64, f64)]) -> [WC; N] {
    let twice = x.map(|v| W::from(2. * v));
    let mut current = [WC::real(0.); N];
    let mut previous = current;
    for &(re, im) in row[1..].iter().rev() {
        let coefficient = WC {
            re: W::from(re),
            im: W::from(im),
        };
        let next = std::array::from_fn(|i| coefficient + current[i].scale(twice[i]) - previous[i]);
        previous = current;
        current = next;
    }
    let constant = WC {
        re: W::from(row[0].0),
        im: W::from(row[0].1),
    };
    std::array::from_fn(|i| constant + current[i].scale(W::from(x[i])) - previous[i])
}

fn envelope(t: f64, edge: Edge) -> WC {
    if t >= SUPPORT {
        return WC::real(0.);
    }
    let (x, row) = edge.row(t);
    clenshaw([x], row)[0]
}

#[inline(always)]
fn apply_rows(fir: &mut [WC], center: usize, end: usize, step: W, edge: Edge) {
    let mut add = |lag: usize, value: WC| {
        let past = value.scale(step);
        fir[center + lag] = fir[center + lag] + past;
        if lag != 0 {
            fir[center - lag] = fir[center - lag] + past.conj();
        }
    };
    let time = |lag: usize| (step * W::from(lag as f64)).value();
    let mut lag = 0;
    while lag + 4 <= end {
        let t: [f64; 4] = std::array::from_fn(|i| time(lag + i));
        let (first, row) = edge.row(t[0]);
        let (last, last_row) = edge.row(t[3]);
        // Times increase, so equal endpoint rows cover both interior lags.
        let values = if t[3] < SUPPORT && std::ptr::eq(row, last_row) {
            clenshaw([first, edge.row(t[1]).0, edge.row(t[2]).0, last], row)
        } else {
            t.map(|v| envelope(v, edge))
        };
        for (i, value) in values.into_iter().enumerate() {
            add(lag + i, value);
        }
        lag += 4;
    }
    for i in lag..end {
        add(i, envelope(time(i), edge));
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[allow(unsafe_code)]
unsafe fn apply_avx2(fir: &mut [WC], center: usize, end: usize, step: W, edge: Edge) {
    apply_rows(fir, center, end, step, edge)
}

#[allow(unsafe_code)]
pub(crate) fn apply(fir: &mut [WC], center: usize, end: usize, step: W, edge: Edge) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        // SAFETY: Both target features have been checked for this process.
        return unsafe { apply_avx2(fir, center, end, step, edge) };
    }
    apply_rows(fir, center, end, step, edge);
}

// The independent test operator sums forward Chebyshev polynomials instead
// of using the setup path's backward Clenshaw recurrence.
#[cfg(test)]
pub(crate) fn oracle_envelope(t: f64, edge: Edge, negative: bool) -> WC {
    if t >= SUPPORT {
        return WC::real(0.);
    }
    let (x, row) = edge.row(t);
    let x = W::from(x);
    let mut previous = W::from(1.);
    let mut current = x;
    let mut sum = WC::real(0.);
    for (degree, &(re, im)) in row.iter().enumerate() {
        let polynomial = if degree == 0 {
            previous
        } else if degree == 1 {
            current
        } else {
            let next = x * W::from(2.) * current - previous;
            previous = current;
            current = next;
            next
        };
        sum = sum
            + WC {
                re: W::from(re),
                im: W::from(im),
            }
            .scale(polynomial);
    }
    if negative {
        sum.conj()
    } else {
        sum
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_envelopes_match_independent_forward_polynomials() {
        for edge in [Edge::Upsample, Edge::Downsample] {
            for segment in 0..downsampling::ROWS.len() {
                for fraction in [0., 0.123, 0.5, 0.999] {
                    let t =
                        (segment as f64 + fraction) * (SUPPORT / downsampling::ROWS.len() as f64);
                    let past = envelope(t, edge);
                    for (negative, value) in [(false, past), (true, past.conj())] {
                        let error = (value - oracle_envelope(t, edge, negative)).value().abs();
                        assert!(error < 1e-28, "t={t} negative={negative}");
                    }
                }
            }
            assert_eq!(envelope(SUPPORT, edge).value().abs(), 0.);
        }
    }
}

#[cfg(test)]
mod batch_tests {
    use super::*;
    fn bits(z: WC) -> [u64; 4] {
        let (rh, rl) = z.re.parts();
        let (ih, il) = z.im.parts();
        [rh.to_bits(), rl.to_bits(), ih.to_bits(), il.to_bits()]
    }
    #[test]
    fn batched_edge_matches_scalar_across_row_boundaries_and_support() {
        for edge in [Edge::Upsample, Edge::Downsample] {
            for spacing in [2., 2.13, 3.675, 4.] {
                let step = W::from(spacing) + W::from(1e-30);
                let end = (SUPPORT / spacing).ceil() as usize + 3;
                let mut expected = vec![WC::real(0.25); 2 * end + 1];
                let mut actual = expected.clone();
                for lag in 0..end {
                    let value = envelope((step * W::from(lag as f64)).value(), edge).scale(step);
                    expected[end + lag] = expected[end + lag] + value;
                    if lag != 0 {
                        expected[end - lag] = expected[end - lag] + value.conj();
                    }
                }
                apply(&mut actual, end, end, step, edge);
                for (i, (a, b)) in actual.into_iter().zip(expected).enumerate() {
                    assert_eq!(bits(a), bits(b), "spacing {spacing}, index {i}");
                }
            }
        }
    }
}
