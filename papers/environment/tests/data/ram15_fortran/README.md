# Fortran RAM v1.5 solution of the verification case

`tl.line` is the output of Collins's Range-dependent Acoustic Model, version 1.5
(13-Sep-00, OALIB archive `ram1.5.f`, built with gfortran 14.2), run on `ram.in`:
the 50 Hz case of `experiments/paper_a/figures/acoustic_validation.py` (source and
receiver at 50 m, seabed sloping from 200 m to 400 m over 40 km, the water profile
switching to a uniform 1530 m/s at 25 km, seabed 1368 m/s, 1.5 g/cm^3,
0.5 dB/wavelength), on a 500 m range step and 2 m depth step with eight Pade terms
and RAM's 20-wavelength absorbing layer ramped to 10 dB/wavelength.
`ram.in` is the template of `experiments/paper_a/benchmark_fortran_ram.py` at that grid.
It is the reference solution of the paper's verification figure.
