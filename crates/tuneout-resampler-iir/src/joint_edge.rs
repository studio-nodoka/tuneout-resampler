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

fn envelope(t: f64, edge: Edge) -> WC {
    if t >= SUPPORT {
        return WC::real(0.);
    }
    let (x, row) = edge.row(t);
    let mut b1 = WC::real(0.);
    let mut b2 = b1;
    for &(re, im) in row[1..].iter().rev() {
        let b = WC {
            re: W::from(re),
            im: W::from(im),
        } + b1.scale(W::from(2. * x))
            - b2;
        b2 = b1;
        b1 = b;
    }
    WC {
        re: W::from(row[0].0),
        im: W::from(row[0].1),
    } + b1.scale(W::from(x))
        - b2
}
pub(crate) fn apply(fir: &mut [WC], center: usize, end: usize, step: W, edge: Edge) {
    for lag in 0..end {
        let t = (step * W::from(lag as f64)).value();
        let past = envelope(t, edge).scale(step);
        fir[center + lag] = fir[center + lag] + past;
        if lag != 0 {
            fir[center - lag] = fir[center - lag] + past.conj();
        }
    }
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
