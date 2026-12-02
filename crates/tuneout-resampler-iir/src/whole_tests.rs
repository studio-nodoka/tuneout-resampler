use crate::{complex::Wide, BufferedResampler, Startup};

#[test]
fn downsampling_rejects_tones_from_the_output_nyquist_onward() {
    for (input_rate, output_rate) in [(96_000, 44_100), (88_200, 48_000)] {
        let mut resampler = BufferedResampler::new(input_rate, output_rate, 1).unwrap();
        for relative_frequency in [1., 1.00025, 1.0005, 1.001] {
            let radians = std::f64::consts::PI * relative_frequency * f64::from(output_rate)
                / f64::from(input_rate);
            let input: Vec<_> = (0..input_rate * 2)
                .map(|n| (radians * f64::from(n)).cos())
                .collect();
            resampler.reset();
            let y = resampler.process_f64(&input, true).unwrap();
            let middle = output_rate as usize;
            let peak = y[middle / 2..middle + middle / 2]
                .iter()
                .copied()
                .map(f64::abs)
                .fold(0., f64::max);
            assert!(
                peak < 1e-5,
                "{input_rate}->{output_rate} at {relative_frequency} Nyquist: {peak:e}"
            );
        }
    }
}

#[test]
fn upsampling_rejects_the_image_at_the_input_nyquist_edge() {
    for (input_rate, output_rate) in [(44_100, 48_000), (48_000, 96_000)] {
        let mut resampler = BufferedResampler::new(input_rate, output_rate, 1).unwrap();
        let nyquist = f64::from(input_rate) / 2.;
        for offset in [2., 4., 50.] {
            let tone = nyquist - offset;
            let input: Vec<_> = (0..input_rate * 2)
                .map(|n| {
                    (std::f64::consts::TAU * tone * f64::from(n) / f64::from(input_rate)).cos()
                })
                .collect();
            resampler.reset();
            let output = resampler.process_f64(&input, true).unwrap();
            let rate = output_rate as usize;
            // One second contains whole cycles of both the tone and its image.
            // Taking the middle second also excludes the endpoint prediction.
            let amplitude = |hz: f64| {
                let mut re = 0.;
                let mut im = 0.;
                for (n, &sample) in output[rate / 2..rate / 2 + rate].iter().enumerate() {
                    let (sin, cos) =
                        (std::f64::consts::TAU * hz * n as f64 / rate as f64).sin_cos();
                    re += sample * cos;
                    im += sample * sin;
                }
                2. * re.hypot(im) / rate as f64
            };
            let image = amplitude(nyquist + offset);
            assert!(
                image < 1e-6,
                "{input_rate}->{output_rate}, {offset} Hz: image {image:e}"
            );
            if offset == 50. {
                assert!((amplitude(tone) - 1.).abs() < 1e-6);
            }
        }
    }
}

#[test]
fn whole_multirate_core_impulse_matches_analytic_selected_points() {
    let from = 96000;
    let to = 44100;
    let center = 64000usize;
    let mut input = vec![0.; 128001];
    input[center] = 1.;
    let mut r = BufferedResampler::with_startup(from, to, 1, Startup::Zero).unwrap();
    let info = r.filter_info();
    let y = r.process_f64(&input, true).unwrap();
    let mut maximum: f64 = 0.;
    let mut where_at = 0;
    let mut selected: Vec<_> = (0..y.len()).step_by(269).collect();
    selected.extend(29300..29501);
    for out in selected {
        let signed_t = out as f64 * from.min(to) as f64 / to as f64
            - center as f64 * from.min(to) as f64 / from as f64;
        let t = signed_t.abs();
        let mut h = crate::prefix::modes()
            .into_iter()
            .fold(Wide::from(0.), |sum, (s, c)| {
                sum + (c * crate::prefix::exp(s.scale(Wide::from(t)))).re
            })
            .value();
        for &(a, b, sr, si, cr, ci) in crate::late_tail_coefficients::MODES {
            if t >= a as f64 && t < b as f64 {
                let u = t - a as f64;
                let (sn, cs) = (si * u).sin_cos();
                h += (sr * u).exp() * (cr * cs - ci * sn);
            }
        }
        let correction = crate::compact_stopband::oracle_delta(Wide::from(t))
            * (Wide::from(1.) - crate::prefix::turnon(Wide::from(t)));
        let pi = Wide::from(std::f64::consts::PI) + Wide::from(1.2246467991473532e-16);
        let carrier = crate::prefix::exp(crate::complex::WideComplex {
            re: Wide::from(0.),
            im: pi * Wide::from(signed_t),
        });
        let edge = (carrier
            * crate::joint_edge::oracle_envelope(
                t,
                crate::joint_edge::Edge::for_rates(from, to),
                signed_t < 0.,
            ))
        .re
        .value();
        let want =
            (h * crate::cosine_shape::factor(Wide::from(t)).value() + correction.value() + edge)
                * from.min(to) as f64
                / from as f64;
        let error = (y[out] - want).abs();
        if error > maximum {
            maximum = error;
            where_at = out;
        }
    }
    println!("whole core: max selected analytic impulse error {maximum:.17e} at {where_at}; startup {} frames",info.startup_lookahead_frames);
    assert!(maximum < 2e-14);
}
