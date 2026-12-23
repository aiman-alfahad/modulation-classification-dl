# Automatic Modulation Classification (AMC) with cumulant features and a 1D-CNN

[![tests](https://github.com/aiman-alfahad/modulation-classification-dl/actions/workflows/tests.yml/badge.svg)](https://github.com/aiman-alfahad/modulation-classification-dl/actions/workflows/tests.yml) ![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

**[▶ Live demo](https://aiman-alfahad.github.io/modulation-classification-dl/)**

Classifies the modulation of a received baseband signal (BPSK, QPSK, 8PSK, 16QAM, 64QAM, PAM4, GFSK, CPFSK)
from 1024 complex samples, under AWGN, carrier phase / frequency offset, phase noise and timing offset.

Three classifiers are compared on the same synthetic data:

| Method | Input | Implementation |
|---|---|---|
| Logistic regression | 24 hand-crafted features (higher-order cumulants, amplitude / phase / frequency statistics, spectral features) | numpy, Adam |
| MLP (24-128-64-8) | same 24 features | numpy backprop, Adam, dropout |
| 1D-CNN (3 conv layers, ~11k parameters) | raw I/Q, 2 x 1024 | numpy (im2col convolution), Adam |

Everything (signal generator, channel, features, models, training loop) is written from scratch in numpy/scipy,
so the project runs on a laptop CPU without PyTorch or a GPU. The dataset is generated on the fly from fixed seeds;
nothing large is stored in the repository.

The `docs/` folder contains a static web page (plain JavaScript, no external assets) that generates a signal in the
browser, computes the same 24 features and runs the exported logistic-regression model.

## Results

Default run: `python run_experiment.py` (8 classes, SNR -10 to +20 dB in 2 dB steps, 11,520 training frames,
1,280 validation frames, 7,680 independent test frames = 60 per class per SNR). All numbers below are copied from
[`results/metrics.json`](results/metrics.json) and [`results/accuracy_vs_snr.csv`](results/accuracy_vs_snr.csv).

| Model | Mean acc. (all SNRs) | Mean acc. (SNR >= 0 dB) | -10 dB | 0 dB | +10 dB | +20 dB | Parameters | Training time |
|---|---|---|---|---|---|---|---|---|
| Features + logistic regression | 84.9 % | 95.7 % | 37.9 % | 89.0 % | 98.5 % | 98.3 % | 200 | 1.7 s (60 epochs) |
| Features + MLP | **86.5 %** | **97.1 %** | 40.0 % | **90.6 %** | **99.4 %** | **99.4 %** | 11,976 | 71 s (60 epochs) |
| 1D-CNN on raw I/Q | 70.8 % | 77.3 % | **45.4 %** | 75.8 % | 77.1 % | 74.0 % | 11,144 | 949 s (12 epochs) |

Chance level is 12.5 %. Times were measured on a shared virtual machine with about 1.5 CPU cores; the whole default
run (data generation, feature extraction, training, evaluation, plots) took 1,091 s (about 18 minutes).
Each SNR point is estimated from 480 test frames, so differences of 1–2 points between neighbouring SNRs are within
statistical noise.

**Robustness check (optional multipath).** Re-running the feature models with an extra 3-tap Rayleigh channel
(`python run_experiment.py --models logreg,mlp --multipath`, results in [`results/multipath/`](results/multipath/))
drops the mean accuracy to 72.1 % (logistic regression) and 76.4 % (MLP); at +10 dB the MLP reaches 88.8 %.
No equaliser is used, so frequency-selective fading distorts the constellations and the cumulants.

### Accuracy vs SNR
![Accuracy vs SNR](results/accuracy_vs_snr.png)

### Per-class accuracy vs SNR
![Per-class accuracy](results/per_class_accuracy_vs_snr.png)

### Confusion matrices at 0 dB and +10 dB
![Confusion MLP](results/confusion_mlp.png)
![Confusion CNN](results/confusion_cnn.png)
(Logistic regression: [`results/confusion_logreg.png`](results/confusion_logreg.png).)

### Example frames (+20 dB, all impairments)
![Example frames](results/example_frames.png)

### Feature space and feature importance
![Cumulant scatter](results/cumulant_scatter_10dB.png)
![Permutation importance](results/feature_importance_mlp.png)

### What the results show
- **Features beat the small CNN here.** With a matched filter and normalised cumulants, the classes are almost
  linearly separable at SNR >= 10 dB (logistic regression 98.5 %). The remaining errors are mostly 16QAM vs 64QAM,
  whose cumulants are close (theoretical C42 = -0.68 vs -0.62).
- **The numpy CNN plateaus at about 75–80 %.** It separates BPSK, PAM4, GFSK and CPFSK almost perfectly, but it
  confuses QPSK with 8PSK and 16QAM with 64QAM even at high SNR. These pairs differ mainly in 4th/8th-order
  phase statistics under a random carrier phase, which a shallow network trained for 12 epochs on about 11k frames
  does not learn. Validation accuracy stopped improving after 5–7 epochs (see
  [`results/training_curves.png`](results/training_curves.png)). Deeper networks, batch normalisation, more data
  and GPU training (as in the RadioML literature) would be the next step.
- **At very low SNR the CNN is slightly better** (45.4 % vs 40.0 % at -10 dB): the cumulant estimates become noisy,
  for example, the CNN still recognises GFSK in 98.3 % of the -10 dB test frames (MLP: 65.0 %).
- **Most useful features** (permutation importance, MLP, SNR >= 0 dB): the 4th-order phase concentration R4,
  the amplitude spread of the matched-filter samples, the spectral line of x² (real-valued BPSK/PAM4) and |C42|.

## Install as a package

```bash
pip install git+https://github.com/aiman-alfahad/modulation-classification-dl.git
```

or download the latest version from [Releases](https://github.com/aiman-alfahad/modulation-classification-dl/releases).

## Method

**Signals** (`amc/signals.py`). Linear modulations use random symbols from unit-power alphabets
(QPSK with a pi/4 offset, square QAM, PAM4 = {-3,-1,1,3}/sqrt(5)), root-raised-cosine pulses (roll-off 0.35,
span 8 symbols) and 8 samples per symbol. GFSK uses a Gaussian frequency pulse (BT = 0.5, h = 0.32, Bluetooth-BR-like);
CPFSK is binary with a rectangular pulse and h = 0.5. Each frame starts at a random point inside a symbol.

**Channel** (`amc/channel.py`), applied in this order:
fractional timing offset (uniform in [0, 1) sample, FFT phase ramp) -> optional 3-tap Rayleigh multipath
(delays 0, 3, 7 samples, exponential power-delay profile) -> random carrier phase -> carrier frequency offset
(uniform in ±5e-5 cycles/sample) -> Wiener phase noise (increment std 0.005 rad/sample) -> AWGN -> unit-power normalisation.
**SNR is defined per sample over the full simulated bandwidth** (signal power / noise variance at 8 samples per
symbol). The symbol-energy ratio is therefore Es/N0 = SNR + 10·log10(8) ≈ SNR + 9 dB.

**Features** (`amc/features.py`). The receiver is assumed to know the symbol rate and the roll-off, but not the
carrier phase, frequency offset or timing. An RRC matched filter is applied and the sampling phase is chosen
blindly by maximum output energy, giving 120 symbol-rate samples. On these: |C20|, |C40|, |C41|, |C42|, |C60|,
|C61|, |C63| and Re(C42), normalised by C21^(k/2); phase concentrations R_k = |E[exp(j·k·phase)]| for k = 1, 2, 4, 8;
amplitude spread and kurtosis. On the oversampled frame: amplitude spread, gamma_max, instantaneous-frequency std /
kurtosis / mean, the spectral lines of x² and x⁴, spectral flatness, in-band power fraction and spectral peak-to-average.
The cumulant code is tested against the theoretical values (BPSK C40 = C42 = -2, QPSK |C40| = 1 and C42 = -1,
16QAM C42 = -0.68).

**Models** (`amc/models.py`). A minimal layer framework (Dense, Conv1D, ReLU, MaxPool1D, GlobalAvgPool, Dropout)
with softmax cross-entropy and Adam. The convolution layers are checked against numerical gradients in the tests.
CNN: Conv(2->16, k=7) - ReLU - MaxPool(4) - Conv(16->32, k=5) - ReLU - MaxPool(4) - Conv(32->48, k=3) - ReLU -
global average pooling - Dense(48->64) - ReLU - Dropout(0.1) - Dense(64->8). For every model, the weights from the
epoch with the best validation accuracy are kept.

**Evaluation.** Training and test sets are generated from different seeds (0 and 1000), so no frame appears in both.
The validation split comes from the training set only.

## How to run

```bash
git clone https://github.com/aiman-alfahad/modulation-classification-dl.git
cd modulation-classification-dl
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m unittest discover tests        # 19 tests, a few seconds
python run_experiment.py --quick         # smoke test, about 1 minute
python run_experiment.py                 # full run (about 18 minutes on ~1.5 CPU cores), writes results/
python run_experiment.py --models logreg,mlp --multipath --out results/multipath   # feature models + multipath
python tools/export_web_model.py         # retrain the logistic regression and embed it in docs/index.html
node tools/check_web_demo.js             # optional: check the JavaScript port against Python
```

Main options of `run_experiment.py`: `--train-per-class-snr` (default 100), `--test-per-class-snr` (60),
`--epochs` (CNN, 12), `--feature-epochs` (60), `--seed` (0), `--models` (`logreg,mlp,cnn`), `--out`,
`--snr-min/--snr-max/--snr-step`, `--cfo-max`, `--phase-noise`, `--multipath`.

Requirements: Python 3.9+, numpy, scipy, matplotlib. Node.js is only needed for the optional JavaScript check.

## Web demo

`docs/index.html` is a single self-contained page (about 31 KB) published with GitHub Pages. It ports the
generator, the channel, the 24 features and the logistic-regression model to plain JavaScript.
`tools/export_web_model.py` rebuilds the exact training set of the default run, retrains the logistic regression
(the test accuracy matches `results/metrics.json`), embeds its weights and the accuracy curves in the page, and writes
`docs/reference_frames.json`. `tools/check_web_demo.js` and `tests/test_web_demo.py` check that the JavaScript
features and probabilities match Python on those reference frames (maximum relative difference about 1e-14).
In the browser, the fractional timing offset uses a windowed-sinc interpolator instead of the FFT method, so the
demo signals are statistically equivalent to the Python ones but not identical.

## Project layout

```
amc/
  signals.py     alphabets, RRC / Gaussian filters, waveform generators
  channel.py     timing offset, multipath, phase, CFO, phase noise, AWGN
  dataset.py     on-the-fly dataset generation (seeded)
  features.py    matched filter, cumulants, 24-feature extractor
  models.py      numpy layers, Adam training loop, logreg / MLP / CNN factories
  train.py       training helpers
  evaluate.py    accuracy vs SNR, confusion matrices, permutation importance
  plots.py       matplotlib figures
run_experiment.py  command-line experiment runner
tools/           web-model export and JavaScript checks
docs/            GitHub Pages demo (index.html, reference_frames.json, .nojekyll)
tests/           unittest suite
results/         figures, metrics.json, CSV files of the default run (+ multipath/)
```

## Assumptions and limits

- **Synthetic data only.** All signals come from the generator in this repository; there are no over-the-air
  recordings and no hardware effects beyond the listed impairments (no IQ imbalance, amplifier non-linearity,
  sample-rate offset or interference).
- **Not comparable with RadioML numbers.** The RadioML datasets (e.g. RML2016.10a: 11 classes including analog
  AM/FM, 128-sample frames; RML2018.01A: 24 classes, 1024-sample frames) use other class sets, other channel models
  and a different SNR convention. Here SNR is per sample at 8× oversampling (Es/N0 ≈ SNR + 9 dB), which makes
  low-SNR accuracy look better than at an equal Es/N0.
- The feature front end assumes a known symbol rate and roll-off; the CFO range is small (residual offset after
  coarse synchronisation). Larger offsets would smear the 4th-order statistics unless corrected first.
- The CNN is deliberately small and trained briefly on CPU in numpy; its numbers show what this setup reaches, not
  the best a deep model can do.
- Results are from a single seed; no confidence intervals beyond the per-SNR sample size noted above.

## License

MIT, see [LICENSE](LICENSE). Copyright (c) 2026 Aiman Mohammed Ali Al-Fahad.
