# Infinite filter design

Infinite combines a compact polyphase FIR prefix, a modal IIR core at a lower
internal rate, and a symmetric edge correction. All accepted ratios use one
normalized modal model.

Both edge corrections use the lower sample rate as their time unit. The
downsampling magnitude is an equal blend of two beta transitions. The
lower-order transition changes the curvature of the roll-off. Both components are
monotone and preserve passband phase.

The upsampling edge combines a Kaiser-windowed sinc with a soft beta shoulder.
It joins smoothly to unity in the passband and zero in the stopband. Its
symmetric impulse uses one envelope for both sides, as in the downsampler.
The generator subtracts the windowed modal response in each direction and
fits the difference on a 13,230-sample half-support.
The build uses the checked-in coefficients. Regenerate them with Python, NumPy
and SciPy using `tools/generate_edge_coefficients.py`.

## Response and timing

An integer rational clock fixes output positions. Finite contributions use FFT
convolution; recursive states handle the modal tail. The public
`frequency_response()` describes the analytic parent before the finite edge
correction. Measure converted PCM to inspect the complete response.
`prototype()` exposes a legacy diagnostic, not the complete buffered converter.

## Streaming and endpoints

The two-sided response needs future input: roughly 410–490 ms for 44.1→48,
48→44.1, 48→96, 96→44.1 and 192→44.1 kHz. Inspect `filter_info()` for the actual
configuration. Fixed internal blocks keep processing independent of caller chunks.

`Startup::Predict` uses bounded autoregressive fits of observed endpoints;
`Startup::Zero` supplies silence outside the record. Prediction can reduce boundary
transients in predictable signals, but cannot reconstruct unobserved audio.

## Precision and limits

Selected coefficient calculations and sums use a two-component floating-point
representation. SIMD, FFT and compensated kernels have different rounding paths;
bit equality across every architecture is not a general guarantee.

Finite guards approximate the recursive tail. Rate, channel, buffer and phase
limits can reject otherwise valid mathematical ratios. Operation and storage
counters have the scope described in the API; they are not CPU benchmarks.
