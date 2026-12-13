# 🧠 Soude — Brainwave Password Manager

> **Your password is in your head. Literally.**

Soude is a **P300 ERP-based authentication system** that verifies users with their own brainwaves using the [g.tec Unicorn Hybrid Black](https://www.unicorn-bi.com/) EEG headset (8 channels, 250 Hz). No keyboard, no passphrase — a brief brain scan against a set of mentally-selected images authenticates the user.

Born at the **Br41n.IO Hackathon** (team SOUDE); now under active development toward congress-grade results.

---

## How it works

1. During enrollment the user privately selects **3 of 20 images** as their "mental password".
2. At login all 20 images flash in random order (**oddball paradigm**, 500 ms SOA + 75 ms blank, ~57.5 s, target rate 15%).
3. Each password image evokes a **P300** — an involuntary positive voltage deflection ~300 ms after a recognized, rare stimulus — strongest on **Cz, Pz, Oz**.
4. Epochs (800 ms post-stimulus) are band-passed 1–10 Hz + 60 Hz notch, baseline-corrected, artifact-rejected (>100 µV p-p) and averaged per class.
5. With an enrolled template, access is **granted** only if both factors pass (primary system **K + ID**):
   - **K** (knowledge): a shrinkage-LDA classifier's evidence that the password images evoked a P300, accumulated by an SPRT;
   - **ID** (identity): a second LDA, trained on the user's own target responses against those of other enrolled participants (background set), must score at or above the user's threshold. The score is normalized against other participants' enrollment responses and cut at a global level set for a 20 % false-accept target on enrollment data (stored in the background set).

   Without a template the app falls back to an amplitude rule (target-vs-non-target difference in 250–500 ms above a fixed threshold and 1.5× the noise in the first 250 ms after the stimulus). A template enrolled without a background set (fewer than 5 other participants) decides with K only, and says so.

The models, formulas and statistics are in [Theory and methods](#theory-and-methods).

---

## Theory and methods

This section states the scientific basis of Soude and the exact models the code implements. Every number below is the value in the code; the module that holds it is named in each subsection. The study design and the decision rules were fixed before any data were collected ([docs/PlanAnalisis.md](docs/PlanAnalisis.md)). **Every result produced so far comes from the simulator; nothing has been recorded with the headset yet.**

**Contents:**
1. [EEG](#1-eeg)
2. [The P300 and the oddball paradigm](#2-the-p300-and-the-oddball-paradigm)
3. [Authentication factors and threat model](#3-authentication-factors-and-threat-model)
4. [Signal processing](#4-signal-processing)
5. [Features](#5-features)
6. [Knowledge factor K: shrinkage LDA and SPRT](#6-knowledge-factor-k-shrinkage-lda-and-sprt)
7. [Identity factor ID](#7-identity-factor-id)
8. [Template similarity B (advisory)](#8-template-similarity-b-advisory)
9. [Amplitude rule (baseline, no template)](#9-amplitude-rule-baseline-no-template)
10. [Decision fusion](#10-decision-fusion)
11. [Enrollment and quality gate](#11-enrollment-and-quality-gate)
12. [Marker-to-sample synchronization](#12-marker-to-sample-synchronization)
13. [Template protection](#13-template-protection)
14. [Evaluation: metrics and statistics](#14-evaluation-metrics-and-statistics)
15. [Assumptions and limitations](#15-assumptions-and-limitations)
16. [References](#16-references)

### 1. EEG

The electroencephalogram (EEG) records voltage differences on the scalp. They come mostly from the summed postsynaptic currents of large populations of cortical pyramidal neurons. These neurons are aligned perpendicular to the cortical surface, so their fields add up when they fire together. On the way to the scalp the currents spread through cerebrospinal fluid, skull and skin (volume conduction). The skull and skin blur and weaken them: scalp EEG is in the 10–100 µV range, and its spatial resolution is a few centimetres. Its temporal resolution is in milliseconds, which is what an event-related potential needs.

The g.tec Unicorn Hybrid Black records 8 channels at $f_s = 250$ Hz. The electrodes sit at the 10-20 positions Fz, C3, Cz, C4, Pz, PO7, Oz and PO8 ([`hardware.py`](neurolock/hardware.py)). The recording around stimulus $k$ is modelled as

```math
\mathbf{x}_k(t) = \mathbf{s}_{y_k}(t) + \mathbf{n}_k(t), \qquad \mathbf{x}_k(t)\in\mathbb{R}^{8},
```

where $\mathbf{s}_{y}(t)$ is the response time-locked to a stimulus of class $y$ (target or non-target). The term $\mathbf{n}_k(t)$ is everything else: ongoing background EEG, which is much larger than an ERP; artifacts from eye blinks, eye movements and muscles; and 60 Hz mains interference. Background EEG is roughly zero-mean with respect to stimulus onset. If the noise is also independent across trials with variance $\sigma^2$, the average of $N$ trials,

```math
\bar{\mathbf{x}}(t) = \frac{1}{N}\sum_{k=1}^{N}\mathbf{x}_k(t) = \mathbf{s}(t) + \frac{1}{N}\sum_{k=1}^{N}\mathbf{n}_k(t), \qquad \mathrm{Var}\big[\bar{\mathbf{x}}(t)\big] = \frac{\sigma^2}{N},
```

keeps the evoked response and shrinks the noise standard deviation by $\sqrt{N}$. With the 15 password epochs of a block, amplitude SNR improves by $\sqrt{15}\approx 3.9$, about 11.8 dB. This is why each password image is shown 5 times.

### 2. The P300 and the oddball paradigm

The **P300**, or more precisely its parietal subcomponent **P3b**, is a positive ERP deflection. It peaks roughly 250–500 ms after a stimulus that is both rare and relevant to the task, and it is largest over the centro-parietal midline (Cz, Pz). Its amplitude grows as the target becomes less probable and as the subject pays more attention to it. Its latency tracks how long the stimulus takes to evaluate. The context-updating account interprets it as revising a working model of the environment when a relevant event occurs [Polich 2007]. A P300 appears only when the subject recognizes a stimulus as relevant, so it reveals which stimuli matter to that person. This is the basis of the P300 speller [Farwell & Donchin 1988] and of P300-based concealed-information tests. Soude uses the same principle as a password: the user's secret images are the rare relevant class.

**Paradigm** ([`stimulus_runner.py`](neurolock/stimulus_runner.py)). A block uses $M = 20$ images, of which $|\mathcal{T}| = 3$ are the password. Each image is shown $R = 5$ times:

```math
N = MR = 100 \text{ stimuli}, \qquad N_{\mathcal{T}} = |\mathcal{T}|R = 15, \qquad p_{\text{target}} = \frac{N_{\mathcal{T}}}{N} = 0.15 .
```

Each image is shown for 500 ms (SOA) followed by a 75 ms blank. The stimulus period is therefore $T = 0.575$ s, a block lasts $NT = 57.5$ s, and password stimuli arrive on average every $T/p_{\text{target}} \approx 3.8$ s. The order is a uniformly random permutation, conditioned on no image appearing twice in a row; the code shuffles and rejects invalid orders, up to 500 tries. Because the 800 ms epoch is longer than $T$, each epoch overlaps the response to the next stimulus. The order is random, so in expectation the overlap is the same for both classes and cancels in the target-minus-non-target difference; it still adds variance.

All images share the same background and luminance. A visual evoked potential therefore does not separate targets from non-targets, and what survives in the difference wave is the cognitive response.

### 3. Authentication factors and threat model

Authentication factors fall into three classes: something you **know**, something you **have** and something you **are** [NIST SP 800-63B]. Soude reads two of them from one EEG recording:

- **K, knowledge.** Which 3 of the 20 images form the secret. There are $\binom{20}{3} = 1140$ possible passwords ($\log_2 1140 \approx 10.2$ bits). An attacker who picks 3 images at random and attends them hits the exact set with probability $1/1140 \approx 0.09\,\%$. The factor is read through the P300: only someone who knows the password produces target responses to the password images.
- **ID, inherence.** How a person's brain responds. ERP latency, morphology and scalp topography differ between individuals and are fairly stable within one person, which makes them usable as a biometric [Armstrong et al. 2015; Ruiz-Blondet et al. 2016].

| Attacker | What they have | What stops them |
|---|---|---|
| **T1, naive impostor** | Does not know the password; attends 3 other images or none | K: the password images evoke no P300 |
| **T2, informed impostor** | Knows the password and attends it, but is not the owner | ID: their target responses do not match the owner's. A pure P300 detector (K alone, or the amplitude rule) accepts them, because knowing the password is enough to produce a P300. |

Out of scope: replayed or injected signals (presentation attacks on the headset), coercion, and an attacker who has a model of the owner's ERP. Both factors come from the same recording, so they are **not independent channels**: anyone who controls the signal path controls both.

### 4. Signal processing

Source: [`signal_processing.py`](neurolock/signal_processing.py) and [`filters.py`](neurolock/filters.py). For a stimulus marker at sample $m$, the raw window is the 225 samples $[m-25,\ m+200)$: 100 ms before the stimulus and 800 ms after it.

1. **Filtering.**
   - An IIR notch at $f_0 = 60$ Hz with $Q = 30$ (−3 dB bandwidth $f_0/Q = 2$ Hz).
   - Then a 4th-order Butterworth band-pass from 1 to 10 Hz, in second-order sections.
   - Both run **forward and backward** (`sosfiltfilt`). The effective magnitude response is $|H(e^{j\omega})|^2$ and the phase is zero, so the filter does not shift the P300 latency.
   - The 1–10 Hz band holds most of the P300's energy. It removes slow drift and most of the muscle and alpha activity.
2. **Baseline correction.** Each channel minus its pre-stimulus mean:

   ```math
   \tilde{x}[n,c] = x[n,c] - \frac{1}{25}\sum_{n'=-25}^{-1} x[n',c], \qquad n = 0,\dots,199 .
   ```

   Only the 200 post-stimulus samples are kept, so the epoch is $\mathbf{X}\in\mathbb{R}^{200\times 8}$.
3. **Artifact rejection.** An epoch is discarded if it contains NaN (samples lost in transmission) or if
   ```math
   \max_{c}\Big(\max_{n}\tilde{x}[n,c]-\min_{n}\tilde{x}[n,c]\Big) > 100\ \mu\text{V}.
   ```
4. **Class averages.** $\bar{\mathbf{X}}_{\mathcal{T}}$ is the mean over target epochs and $\bar{\mathbf{X}}_{\mathcal{N}}$ over non-target epochs. The models below use single epochs, kept in presentation order.

### 5. Features

Source: [`decision.py`](neurolock/decision.py). Each epoch becomes the mean of consecutive windows of $L = 12$ samples per channel. The code calls these 50 ms windows; at 250 Hz, 12 samples are 48 ms.

```math
f_{k,c}(\mathbf{X}) = \frac{1}{L}\sum_{n=kL}^{kL+L-1}\tilde{x}[n,c], \qquad k = 0,\dots,15,\quad c = 1,\dots,8 .
```

This gives $16\times 8 = 128$ features $\mathbf{f}\in\mathbb{R}^{128}$ covering 0–768 ms; the last 8 samples are dropped. Window averaging is a boxcar low-pass filter followed by decimation. It keeps the slow ERP shape, cuts residual noise and reduces dimension, which is the standard spatio-temporal ERP feature set [Blankertz et al. 2011].

### 6. Knowledge factor K: shrinkage LDA and SPRT

**Epoch classifier.** The classifier is trained on all enrollment epochs of the user, with $y=1$ for target and $y=0$ for non-target. LDA assumes Gaussian classes with a shared covariance, $\mathbf{f}\mid y \sim \mathcal{N}(\boldsymbol{\mu}_y, \boldsymbol{\Sigma})$. Under that model the log-likelihood ratio is linear:

```math
\ell(\mathbf{f}) = \ln\frac{p(\mathbf{f}\mid y=1)}{p(\mathbf{f}\mid y=0)} = \mathbf{w}^\top\mathbf{f} + b_0,
\qquad \mathbf{w} = \boldsymbol{\Sigma}^{-1}(\boldsymbol{\mu}_1-\boldsymbol{\mu}_0),
\qquad b_0 = -\tfrac{1}{2}\,\mathbf{w}^\top(\boldsymbol{\mu}_1+\boldsymbol{\mu}_0).
```

There are 128 dimensions and only a few hundred epochs (75 of them targets with 5 enrollment blocks), so the sample covariance $\mathbf{S}$ is poorly conditioned. The code uses the **Ledoit–Wolf shrinkage** estimator [Ledoit & Wolf 2004]:

```math
\hat{\boldsymbol{\Sigma}} = (1-\gamma)\,\mathbf{S} + \gamma\,\nu\,\mathbf{I}, \qquad \nu = \frac{\mathrm{tr}\mathbf{S}}{d},\quad d = 128 .
```

The shrinkage $\gamma\in[0,1]$ is chosen analytically to minimize the expected squared error. In code this is scikit-learn's `LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")`. Its decision function is the log posterior odds, $\ell(\mathbf{f}) + \ln(\pi_1/\pi_0)$, with the class proportions of the training set as priors. The code subtracts $\ln(\pi_1/\pi_0)$ to recover the pure likelihood ratio $\ell$. Priors are not evidence, and the sequential test below needs likelihood ratios only.

**Sequential probability ratio test** [Wald 1945]. For an attempt the hypotheses are:
- $H_1$: the password images evoke this user's target response;
- $H_0$: they evoke a non-target response.

Non-password images are non-targets under both hypotheses, so their likelihood ratio is 1 and they carry no evidence. The test accumulates only the password epochs $j = 1, 2, \dots$, in presentation order, each log-likelihood ratio clipped to $[-c, c]$ with $c = 1$:

```math
S_n = \sum_{j=1}^{n}\mathrm{clip}\big(\ell(\mathbf{f}_j),\,-c,\,c\big).
```

It stops at the first $n$ at which $S_n$ crosses a threshold:

```math
S_n \ge A = \ln\frac{1-\beta}{\alpha} \;\Rightarrow\; \text{ACCEPT}, \qquad
S_n \le B = \ln\frac{\beta}{1-\alpha} \;\Rightarrow\; \text{REJECT}.
```

| Parameter | Value |
|---|---|
| α (nominal false-accept rate) | 0.01 |
| β (nominal false-reject rate) | 0.05 |
| $A = \ln 95$ | 4.554 |
| $B = \ln(0.05/0.99)$ | −2.986 |

Consequences of these choices:
- The paradigm has fixed length. If all password epochs are used up without crossing either threshold (state CONTINUE), the decision is **REJECT**: ambiguous evidence never grants access.
- Clipping bounds each step to $|\Delta S| \le 1$. Acceptance therefore needs at least $\lceil A\rceil = 5$ password epochs and rejection at least $\lceil |B| \rceil = 3$, and no single outlying epoch decides the test.
- The decision time is (stimuli presented until the stop) × 0.575 s.
- Wald's thresholds guarantee α and β only for independent, identically distributed log-likelihood ratios drawn from the true densities. Here the densities are estimated, the steps are clipped and the test is truncated at 15 epochs. The α and β above are design values; the real error rates are what the evaluation measures (§14).

### 7. Identity factor ID

Source: [`identity.py`](neurolock/identity.py). K learns "this is a P300 to the password", and an informed impostor (T2) produces exactly that. The identity factor instead compares the user's target responses with **other people's** target responses.

**Model.** A second shrinkage LDA, with the prior removed as in §6:
- positive class: the user's own enrollment target epochs (session S1);
- negative class: the S1 target epochs of a **background set** $\mathcal{B}$ of other participants.

The background set excludes the user. In the evaluation it also excludes the attacker of each attempt. At least 5 background participants and 2 enrollment blocks are required; with fewer, the template decides with K only and says so. Call the resulting log-likelihood ratio $\ell_{\text{ID}}$.

**Score** of an attempt: the clipped sum over all clean password epochs (not sequential):

```math
s = \sum_{j\in\mathcal{T}}\mathrm{clip}\big(\ell_{\text{ID}}(\mathbf{f}_j),\,-1,\,1\big).
```

**Threshold.** It is set using only S1 data, in four steps:
1. **Impostor scores $\mathcal{I}$.** For each background participant $o$, train a model with $\mathcal{B}\setminus\lbrace o\rbrace$ and score each S1 block of $o$. This gives scores of people the model has never seen.
2. **Score normalization.** Z-norm [Auckenthaler et al. 2000]: $z = (s-\mu_{\mathcal{I}})/\sigma_{\mathcal{I}}$, using the mean and standard deviation of $\mathcal{I}$.
3. **Global cut.** Pool the impostor $z$-scores of all enrolled participants and take the $(1-\varphi)$ quantile, $z^{\star} = Q_{1-\varphi}\big(\lbrace z\rbrace\big)$ with $\varphi = 0.20$. This target false-accept rate is the study's operating point (§9.2 of the plan). $z^{\star}$ is computed once, when the background set is built, and stored with it.
4. **Per-user threshold** and decision:

   ```math
   \tau_u = \mu_{\mathcal{I}} + z^{\star}\sigma_{\mathcal{I}}, \qquad \text{ID passes} \iff s \ge \tau_u .
   ```

If the background set has no global cut, the threshold falls back to the user's S1 equal-error point. That point uses genuine scores from leave-one-block-out cross-validation and the impostor set $\mathcal{I}$.

### 8. Template similarity B (advisory)

Source: [`biometrics.py`](neurolock/biometrics.py). The difference wave in feature space is

```math
\mathbf{d} = \frac{1}{|\mathcal{T}|}\sum_{j\in\mathcal{T}}\mathbf{f}_j - \frac{1}{|\mathcal{N}|}\sum_{j\in\mathcal{N}}\mathbf{f}_j \;\in\mathbb{R}^{128}.
```

It is restricted to windows $k = 5,\dots,10$ (240–528 ms) on all 8 channels, giving 48 values $\mathbf{a}$ for the session and $\mathbf{b}$ for the template. B is their Pearson correlation:

```math
B = \frac{(\mathbf{a}-\bar{a}\mathbf{1})^\top(\mathbf{b}-\bar{b}\mathbf{1})}{\lVert\mathbf{a}-\bar{a}\mathbf{1}\rVert\,\lVert\mathbf{b}-\bar{b}\mathbf{1}\rVert}\in[-1,1],
```

with $B = 0$ if either wave is flat. Its threshold comes from leave-one-block-out cross-validation on enrollment: $b^{\star} = \max\big(0,\ \min_i B_i^{\text{CV}} - 0.10\big)$. B is **logged but does not decide** by default. Setting `SOUDE_B_VETO=1` makes it a veto. In early simulations, K already rejected the informed impostors, so the veto only added false rejections.

### 9. Amplitude rule (baseline, no template)

This rule decides when there is no enrolled template, and it is the reference system for hypothesis H2. It uses the channel average over $\mathcal{P} = \lbrace \text{Cz}, \text{Pz}, \text{Oz}\rbrace$ of the target-minus-non-target difference:

```math
\delta[n] = \frac{1}{|\mathcal{P}|}\sum_{c\in\mathcal{P}}\Big(\bar{X}_{\mathcal{T}}[n,c]-\bar{X}_{\mathcal{N}}[n,c]\Big).
```

Two quantities come from it:
- the P300 amplitude, $\Delta = \mathrm{mean}_{n\in[62,125)}\delta[n]$, the mean over 248–500 ms;
- the noise floor, $\sigma_{\text{early}} = \mathrm{std}_{n\in[0,62)}\delta[n]$, over 0–248 ms after the stimulus, where no cognitive ERP is expected.

Access is granted if and only if both conditions hold:

```math
\Delta \ge 1.5\ \mu\text{V} \quad\text{and}\quad \Delta \ge 1.5\,\sigma_{\text{early}}.
```

The sign matters: a negative difference is not a P300. The rule uses the window **mean**, not the peak. The maximum of 63 noise samples is biased upward: with about 5 µV of averaged noise it is around 15 µV, which would produce false accepts. The log also reports $\text{SNR}_{\text{dB}} = 20\log_{10}(\Delta/\sigma_{\text{early}})$ when $\Delta > 0$.

### 10. Decision fusion

The primary system is **K + ID**:

```math
\text{ACCEPT} \iff \big(S_n \ge A\big)\ \wedge\ \big(s \ge \tau_u\big)\quad[\wedge\ (B \ge b^{\star}) \text{ only if } \text{SOUDE\_B\_VETO}=1].
```

Suppose the two factors were independent. Then $\text{FAR} = \text{FAR}_K\cdot\text{FAR}_{\text{ID}}$ and $\text{FRR} = 1-(1-\text{FRR}_K)(1-\text{FRR}_{\text{ID}})$. Against an informed impostor $\text{FAR}_K \approx 1-\text{FRR}_K$, so $\text{FAR}_{T2} \approx \text{FAR}_{\text{ID}}$, which is close to $\varphi$ by construction. Against a naive impostor, K does the work. Both scores are computed from the same epochs, so independence is only an approximation; the evaluation measures the actual joint rates.

### 11. Enrollment and quality gate

**Enrollment** (session S1, 5 blocks; [`biometrics.py`](neurolock/biometrics.py)) runs in four steps:
1. Blocks that fail the quality gate are dropped; at least 2 valid blocks are needed.
2. Leave-one-block-out cross-validation scores each block against a model trained on the others, never on itself. This gives the CV values of B and K.
3. The final K model is trained on all valid blocks.
4. The ID model is fitted against the background set, if one is present.

**Quality gate** ([`quality.py`](neurolock/quality.py)). The same rules apply live, at enrollment and when a saved session is reanalysed.

| Verdict | Rule |
|---|---|
| ABORT (setup problem; the experimenter fixes it) | flat channel: detrended raw σ < 0.5 µV<br>noisy channel: σ in 1–10 Hz > 50 µV<br>marker–sample residual > 20 ms (with ≥ 10 markers)<br>estimated sample rate off by > 1 %<br>missing markers |
| RETRY (transient; the participant repeats) | > 50 % of epochs rejected<br>< 5 valid epochs per class |

Every RETRY and ABORT counts towards the failure-to-acquire rate (FTA).

### 12. Marker-to-sample synchronization

Source: [`brain_engine.py`](neurolock/brain_engine.py). The stimulus clock (`perf_counter`) and the sample stream have to be aligned. Packet $j$ arrives at time $t_j$ carrying cumulative sample count $k_j$. If its transmission delay is $\delta_j \ge \delta_{\min}$,

```math
t_j = a + \frac{k_j}{f_s} + (\delta_j - \delta_{\min}),
```

where the constant $a$ absorbs $\delta_{\min}$. The fastest packets give the tightest bound, so the code estimates

```math
\hat{a} = \min_{j\,\in\,\text{last 5 s}}\Big(t_j - \frac{k_j}{f_s}\Big).
```

A stimulus shown at time $t$ is then assigned the sample $\hat{n}(t) = \max\big(n_{\text{received}},\ \mathrm{round}((t-\hat{a})f_s)\big)$. Until 50 packets (about 0.8 s) have arrived, the code uses the count of samples received so far. The arrival clock removes the read-block delay (4 samples = 16 ms) and transmission jitter. What remains is a constant latency: the display delay plus $\delta_{\min}$. It is the same for enrollment and authentication, so it does not bias the comparison, and only a photodiode can measure it.

### 13. Template protection

The template stores:
- the K classifier weights;
- the feature-space difference wave (an average; **no raw EEG**);
- the thresholds;
- the ID model;
- the password image IDs.

It is sealed with AES-256-GCM, using a random 96-bit nonce and a 32-byte key from `SOUDE_TEMPLATE_KEY`, which is never stored in the repository. The plaintext header (subject, format version) is authenticated as associated data, so editing it makes decryption fail. The background set uses the same scheme.

### 14. Evaluation: metrics and statistics

Source: [`analysis/evaluate.py`](analysis/evaluate.py). Templates use only S1. Sessions S2 and S3 (24 h to 14 days apart) are only scored; they are never used for training or for setting thresholds. In the study all participants share the same password; that is what makes T2 attempts possible.

**Attempt types:**
- **genuine**: an S2/S3 genuine block against its owner's template;
- **T1**: a naive-impostor block against the claimed template;
- **T2**: participant $j$'s genuine block against participant $i$'s template, for every $i \ne j$.

**Metrics.** Attempts that failed to acquire are excluded. Let $a_r\in\lbrace 0,1\rbrace$ be the decision of system $s$ on attempt $r$ and $w_r$ its weight:

```math
\text{FRR} = 1 - \frac{\sum_{r\in G} w_r a_r}{\sum_{r\in G} w_r}, \qquad
\text{FAR}_{T1} = \frac{\sum_{r\in T1} w_r a_r}{\sum_{r\in T1} w_r}, \qquad
\text{FAR}_{T2} = \frac{\sum_{r\in T2} w_r a_r}{\sum_{r\in T2} w_r}.
```

FTA is the weighted fraction of genuine and T1 attempts with a RETRY or ABORT verdict. Point estimates use $w_r = 1$. The terms follow ISO/IEC 19795-1.

**Bootstrap over participants** [Efron & Tibshirani 1993]. Attempts that share a participant are not independent; every T2 pair shares two. Each replicate therefore draws $P$ participants with replacement, giving counts $c_p$, and reweights each attempt:
- genuine: $w_r = c_{\text{claimed}}$;
- T2, and T1 when the impostor's ID is recorded: $w_r = c_{\text{claimed}}\,c_{\text{attacker}}$.

The 95 % CI is the 2.5–97.5 percentile range over 2000 replicates.

**Hypotheses** (α = 0.05):
- **H1**: genuine blocks show a larger P300 difference than naive-impostor blocks. Per participant, take the mean $\Delta$ (§9) of genuine blocks and of T1 blocks, then run a paired, one-sided Wilcoxon signed-rank test (alternative: genuine > T1; needs ≥ 5 pairs).
- **H2**: the individual template reduces informed-impostor acceptance:

  ```math
  \Delta\text{FAR}_{T2} = \text{FAR}_{T2}(\text{amplitude rule}) - \text{FAR}_{T2}(\text{K+ID}).
  ```

  H2 is supported if its bootstrap 95 % CI excludes 0. The change in FRR is reported next to it.

**Secondary policy.** Up to 2 attempts per transaction. A transaction is accepted if any attempt is accepted, and counts as FTA only if every attempt failed to acquire. These rates are measured on recorded attempt pairs; they are not derived from an independence assumption.

**Score-level curves.** AUC is $P(g > i) + \tfrac12 P(g = i)$, the Mann–Whitney statistic. EER is the point where FAR equals FRR. Both sweep the threshold on the test data, so they are an **optimistic bound**, reported for comparison only; the decisions above use thresholds fixed in advance.

**Sensitivity analyses:** number of repetitions per decision (decision length) and number of enrollment blocks.

### 15. Assumptions and limitations

- All results so far come from the simulator ([`analysis/simulate_cohort.py`](analysis/simulate_cohort.py)); they test the analysis, not the system.
- Wald's α and β are design values (§6). The LDA's Gaussian, shared-covariance model is an approximation that shrinkage makes robust; it is not assumed to hold exactly.
- K and ID use the same epochs, so their errors may be correlated (§10).
- The ID threshold is only as good as the background set: a minimum of 5 participants, drawn from the same population.
- The password space is small (about 10.2 bits); K alone is weak against guessing, which is one reason for the second factor.
- Long-term stability of the ERP beyond the S1–S3 span is not tested.

### 16. References

- Auckenthaler, R., Carey, M., & Lloyd-Thomas, H. (2000). Score normalization for text-independent speaker verification systems. *Digital Signal Processing*, 10(1–3), 42–54.
- Armstrong, B. C., Ruiz-Blondet, M. V., Khalifian, N., Kurtz, K. J., Jin, Z., & Laszlo, S. (2015). Brainprint: Assessing the uniqueness, collectability, and permanence of a novel method for ERP biometrics. *Neurocomputing*, 166, 59–67.
- Blankertz, B., Lemm, S., Treder, M., Haufe, S., & Müller, K.-R. (2011). Single-trial analysis and classification of ERP components — A tutorial. *NeuroImage*, 56(2), 814–825.
- Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
- Farwell, L. A., & Donchin, E. (1988). Talking off the top of your head: Toward a mental prosthesis utilizing event-related brain potentials. *Electroencephalography and Clinical Neurophysiology*, 70(6), 510–523.
- ISO/IEC 19795-1. Information technology — Biometric performance testing and reporting — Part 1: Principles and framework.
- Ledoit, O., & Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. *Journal of Multivariate Analysis*, 88(2), 365–411.
- NIST SP 800-63B. *Digital Identity Guidelines: Authentication and Lifecycle Management*.
- Polich, J. (2007). Updating P300: An integrative theory of P3a and P3b. *Clinical Neurophysiology*, 118(10), 2128–2148.
- Ruiz-Blondet, M. V., Jin, Z., & Laszlo, S. (2016). CEREBRE: A novel method for very high accuracy event-related potential biometric identification. *IEEE Transactions on Information Forensics and Security*, 11(7), 1618–1629.
- Wald, A. (1945). Sequential tests of statistical hypotheses. *The Annals of Mathematical Statistics*, 16(2), 117–186.
- Wilcoxon, F. (1945). Individual comparisons by ranking methods. *Biometrics Bulletin*, 1(6), 80–83.

---

## Project structure

```text
Soude/
├── run.py                       # entry point:  python run.py
├── requirements.txt
├── LICENSE                      # MIT
├── .env.example                 # plantilla de configuración (copiar a .env)
├── neurolock/                   # paquete núcleo
│   ├── hardware.py              # Unicorn: 250 Hz, montaje de 8 canales, paquete de datos
│   ├── devices.py               # fuentes: RealUnicorn, FreeUnicorn (serie), LSLUnicorn, MockUnicorn
│   ├── brain_engine.py          # adquisición: búfer circular y marcadores sincronizados
│   ├── stimulus_runner.py       # paradigma oddball (tiempos, 20 imágenes, 100 estímulos)
│   ├── filters.py               # filtros SOS (P300 1–10 Hz, notch 60 Hz)
│   ├── signal_processing.py     # épocas, promediado, AuthenticationPipeline
│   ├── decision.py              # clasificador de época (LDA) + SPRT → K
│   ├── identity.py              # factor de identidad (K + ID) y conjunto de fondo cifrado
│   ├── biometrics.py            # enrolamiento, plantilla cifrada, similitud B
│   ├── enrollment.py            # un bloque de enrolamiento (app y CLI)
│   ├── quality.py               # compuerta de calidad de un bloque
│   ├── signal_quality.py        # calidad de contacto por varianza
│   ├── session_schema.py        # esquema de sesión: lectura, validación, reanálisis
│   ├── data_logger.py           # guarda cada bloque en logs/<sujeto>/S<n>/<bloque>/
│   ├── study.py                 # protocolo: plan por sesión, avance, incidencias
│   ├── sync.py                  # medidas de sincronía (tools/measure_sync.py)
│   ├── monitor_core.py          # fuentes local/LSL, calidad, espectro, ERP en vivo
│   └── ui/                      # app PyQt6
│       ├── app.py               # main()
│       ├── config.py            # configuración desde el .env
│       ├── main_window.py       # ventana principal y flujo de autenticación
│       ├── enrollment_flow.py   # enrolamiento biométrico (varios bloques)
│       ├── workers.py           # hilos de un bloque de estímulos
│       ├── screens/             # inicio, estímulos, resultado, elección de contraseña
│       ├── widgets.py, theme.py, stimuli.py
│       ├── monitor.py           # Signal Monitor (también solo: python -m neurolock.ui.monitor)
│       └── erp_viewer.py        # gráfica del ERP
├── analysis/
│   ├── run_study.py             # análisis completo en un comando (o ensayo con --simulate)
│   ├── evaluate.py              # S1 → S2/S3: FRR, FAR T1/T2, H1, H2, bootstrap
│   ├── figures.py               # figuras del artículo
│   ├── simulate_cohort.py       # cohorte simulada con el protocolo
│   ├── scenarios.py             # escenarios pesimistas y tamaño de muestra
│   ├── identity_experiment.py   # variantes del factor de identidad (§9.1 del plan)
│   └── calibrate_mock_noise.py  # escala de ruido del simulador desde EEG real
├── tools/
│   ├── study_console.py         # consola del experimentador
│   ├── enroll.py                # enrolamiento biométrico por consola
│   ├── build_background.py      # conjunto de fondo del factor de identidad
│   ├── measure_sync.py          # medición de sincronía (sesión técnica)
│   ├── debug_viewer/            # visor de sesiones grabadas: python tools/debug_viewer <sesión>
│   ├── lsl_sender.py            # emisor LSL (modo dos máquinas)
│   └── lsl_monitor.py           # monitor de consola (--source mock|lsl|real)
├── tests/                       # pytest (la interfaz, sin pantalla)
├── assets/                      # logo y fuentes (OFL.txt; imágenes 00–19.png opcionales)
├── docs/                        # plan de análisis, protocolo, seguridad, diseño
├── data/                        # plantillas, fondo y datasets (fuera de git)
└── logs/                        # sesiones grabadas (fuera de git)
```

---

## Installation

```bash
git clone https://github.com/PlekDev/Soude.git
cd Soude
pip install -r requirements.txt
```

Python 3.10+. For real hardware, install the **g.tec Unicorn Suite** (Windows) — the `UnicornPy` SDK is not pip-installable; point `UNICORN_SDK_PATH` at it (see below).

---

## Running

### Simulator mode (no hardware)

```bash
python run.py
```

Without `UNICORN_SERIAL` the app uses `MockUnicorn` (synthetic pink-noise EEG with realistic injected P300s). Everything — enrollment, biometric enrollment, scan, logging — works.

### Real headset

Copy `.env.example` to `.env` and fill in:

```ini
UNICORN_SERIAL=UN-XXXX.XX.XX
UNICORN_SDK_PATH=C:\Program Files\gtec\Unicorn Suite\Hybrid Black\Unicorn Python\Lib
```

Gel all 8 electrodes, verify impedance in Unicorn Recorder (<10 kΩ), then `python run.py`.

### Two-machine mode (LSL over LAN)

The machine with the licensed dongle runs `python tools/lsl_sender.py` (or the main app — the engine always re-broadcasts as LSL stream `Unicorn_EEG`). The receiving machine sets `UNICORN_SERIAL=LSL` in its `.env` and runs `python run.py` normally.

### Signal Monitor (local or over LSL)

**SIGNAL MONITOR** in the app shows the headset like the Unicorn Suite does: filtered traces with a fixed µV scale, per-channel quality (OK / LINE / NOISY / FLAT), spectrum, and a live **ERP / P300** tab (target vs non-target, Cz/Pz/Oz) built from the stimulus markers while a scan runs.

To watch from a second machine, run the monitor on its own:

```bash
python -m neurolock.ui.monitor      # SCAN LSL → pick Unicorn_EEG (+ Soude_Markers) → CONNECT
```

The EEG is always broadcast as `Unicorn_EEG`. For the remote ERP, the machine running the scan must also set `SOUDE_LSL_MARKERS=1`. **This broadcasts which images are the password**, so use it only for testing on a trusted network.

**● REC** records the continuous signal of the connected source (local or LSL) with its markers, e.g. to check electrode placement or a resting baseline before a session. Type an optional label (`P01_rest`) and press REC; press STOP (or leave the monitor / change source) to save to `logs/monitor/<YYYYmmdd_HHMMSS>_<label>/`: `recording.npz` (8 EEG channels in µV, sample index, markers, LSL timestamps when the source is LSL), `eeg.csv` (the same as a table) and `meta.json` (source, duration, per-channel quality, lost samples). These recordings are not study sessions and the analysis tools ignore them. If the monitor falls behind the source buffer, missing samples are counted (`lost_samples`, `gaps`), never filled in.

### Environment switches

| Variable | Effect |
|---|---|
| `UNICORN_SERIAL` | empty = simulator · serial = real headset · `LSL` = network receiver |
| `UNICORN_SDK_PATH` | folder containing `UnicornPy` (real hardware only) |
| `SOUDE_DEBUG=1` | faulthandler + Qt debug logging |
| `SOUDE_TEMPLATE` / `SOUDE_TEMPLATE_KEY` | encrypted biometric template and its AES-256 key (see `tools/enroll.py` or the app's biometric enrollment) |
| `SOUDE_MARKER_ASSIGNMENT` | `arrival-clock` (default): each stimulus marker gets the sample due at its time, from the packet-arrival clock. `received`: samples received so far, quantized to the 4-sample read block (old behaviour). Recorded in `session.json` (`device.marker_assignment`); `markers.csv` keeps both indices |
| `SOUDE_BACKGROUND` | encrypted background set for the identity factor (default `data/background.bkg`; build it with `python tools/build_background.py` from the S1 sessions in `logs/`). Without it, new templates use K only |
| `SOUDE_ENROLL_BLOCKS` | biometric enrollment blocks in the app (min 3, default 5 as in the study protocol, `neurolock/study.py`) |
| `SOUDE_B_VETO=1` | the template similarity B can veto access. Default: off — B is a secondary analysis, computed and logged only; the identity factor is ID (K + ID) |
| `SOUDE_LSL_MARKERS=1` | also broadcast stimulus markers over LSL (reveals the password on the network) |

---

## Tests

```bash
pytest
```

Runs without hardware in ~40 s: ring buffer, filters (including real 60 Hz attenuation asserts), mock P300 injection, the full authentication pipeline (must GRANT on injected P300s, and its session log must reanalyse to the same result), decision (SPRT), biometric template, monitor and the session schema.

---

## Session logs

Each block — authentication **and** enrollment — is saved per participant and session (schema: `neurolock/session_schema.py`):

```
logs/
  index.csv                                  one row per block: subject, session, type, quality, decision, path
  P01/
    S1/20261212_101500_enrollment/ …
    S2/20261219_093000_genuine/ …
    S2/20261219_094500_impostor_naive/ …
```

Inside each block folder:

- `session.json` — `subject_id` (pseudonym), `session_number` (1–3), `block_type` (`enrollment` | `genuine` | `impostor_naive`), start/end time, software version (git commit + uncommitted-changes flag), device, paradigm and processing parameters, decision policy (SPRT α/β/clip, B veto), template id (sha256, not its content), quality gate report, decision with its K (SPRT) and B scores. Validated before writing.
- `markers.csv` — one row per stimulus: image, target, sample index, timestamp, valid, reject reason
- `epochs.npz` — the **raw** window of every stimulus including the 100 ms pre-stimulus baseline (`raw_<i>`, `pre_samples`): what reanalysis uses
- `continuous.npz` — the whole block as recorded, from 10 s before the first stimulus to the end of the last epoch: 8 EEG channels (µV), accelerometer, gyroscope, battery, and `first_sample_index` in the same sample index as `markers.csv`
- `eeg.csv` — the same 8 EEG channels as a table (`sample_index`, `time_s` from the first stimulus, `Fz … PO8`, `stimulus`, `is_target`), for a spreadsheet or quick plots
- `summary.txt` — human-readable summary

`find_sessions("logs", subject_id="P01", block_type="genuine")` and `load_continuous(dir)` are in `neurolock/session_schema.py`.

**Quality gate** (`neurolock/quality.py`, same rules live, in enrollment and offline): before any decision every block gets `OK`, `RETRY` (transient: > 50 % epochs rejected or < 5 valid epochs per class — the participant tries again) or `ABORT` (setup: a flat or persistently noisy channel, marker–sample misalignment > 20 ms, sampling rate off by > 1 %, missing stimuli — the experimenter fixes it). RETRY/ABORT carry no decision and count toward the failure-to-acquire rate; the report (per-channel σ, sync residual and estimated rate) goes into `session.json`, and `reassess(dir)` recomputes it. The 20 ms sync tolerance is provisional until the timing is measured with the headset (§5.4); a constant display→EEG latency needs a photodiode and is not detected here.

The experimenter sets subject, session and block type on the home screen (`impostor_naive` attempts use the *claimed* subject, i.e. the template being attacked, and the IMPOSTOR field records who actually sat the block as `impostor_id`, so impostors count as participants in the evaluation's bootstrap); `tools/enroll.py --session N` logs enrollment blocks. A session reanalyses from those files alone:

```python
from neurolock.session_schema import reanalyze, enrollment_block
from neurolock.biometrics import enroll
reanalyze("logs/<id>")                                         # baseline rule
tpl = enroll([enrollment_block(d) for d in s1_dirs], "P01", targets).template
reanalyze("logs/<id>", template=tpl)                           # K and B
```

`markers.csv` reveals the password images: `logs/` is sensitive and git-ignored. Inspect a session with `python tools/debug_viewer logs/<subject>/S<n>/<block>`.

---

## Sync measurement (technical session)

```bash
python tools/measure_sync.py                    # timing, no person needed (headset on, or --mock)
python tools/measure_sync.py --vep --fullscreen # flash VEP with a team member wearing the headset
```

Timing mode checks the stimulus schedule, mark → paint delay, each marker's alignment with the sample clock (estimated from packet arrivals), the effective rate and samples lost in transmission (Unicorn counter), against the quality-gate tolerances. VEP mode measures the whole chain (display + transmission + marker assignment) against the occipital flash response (~100 ms). With `--mock --vep --vep-window 0.25 0.5` it validates the analysis on the simulator's injected P300 (≈350 ms). Not measured: monitor input lag (needs a photodiode) and a constant transmission latency. Output: `logs/sync/<date>_<mode>/`.

Samples lost in transmission (device counter jumps) are logged per block (`quality.lost_samples` in `session.json`); epochs whose window contains a gap are rejected (`lost_samples`). The counter is read with UnicornPy and in the simulator; the direct-serial and LSL sources do not provide it.

## Study console (experimenter)

```bash
python tools/study_console.py overview                 # progress and next-session windows (informative)
python tools/study_console.py next P001 2              # next block per the randomized plan
python tools/study_console.py note P001 2 "readjusted Pz"
python tools/study_console.py sheet P001 2             # session sheet (protocol Annex C)
```

Nothing is validated or blocked: the experimenter decides what to record, and the console only reports progress.

Each session's block order and naive-impostor condition (attend 3 other symbols, or none) are drawn once and stored in `logs/<subject>/S<n>/plan.json`; incidents go to `incidents.csv` next to it. The participant sits their own naive-impostor block (protocol §4.3): leave IMPOSTOR empty.

## Evaluation

The whole analysis runs with one command, the same for a dry run and for the study data:

```bash
python analysis/run_study.py --simulate 20 --out results/dry_run   # dry run, simulated cohort
python analysis/run_study.py --logs logs --out results/study       # study data
```

It writes `summary.md` (provenance: commit, dataset hash, seeds; the parameters fixed by the plan, with any deviation marked; inventory; primary-system FRR / FAR-T1 / FAR-T2 with CIs; H1 and H2 verdicts), `inventory.md` / `inventory.csv` (sessions per participant against the protocol, deviations, incidents, excluded blocks), `manifest.csv` (SHA-256 of every file analysed), `run.json`, the full evaluation in `eval/` and the paper figures in `figures/` (one IEEE column wide; PDF with embedded fonts, PNG at 300 dpi and the CSV of the plotted values, plus draft captions): grand-average ERP, ΔP300 per participant (H1), FRR against FAR-T2 per system (H2) and time to the SPRT decision. Figures from simulated data say so in the image. `python analysis/figures.py --run <folder>` redraws them from a finished run. With study data only sessions recorded with the headset (`RealUnicorn`, `FreeUnicorn`, `LSLUnicorn`) are analysed; simulator sessions (`MockUnicorn`, `SimulatedParticipant`) are listed as excluded (`--any-device` keeps them, for tests). The output folder must be new, so every run stays whole. The steps can also be run on their own:

```bash
python analysis/evaluate.py --logs logs --out results/eval [--headset-only]
```

Templates are enrolled **only from each participant's S1 blocks** that passed the quality gate; S2/S3 are only evaluated. With the common password, each genuine block is also scored against every other participant's template (T2, informed impostor); `impostor_naive` blocks give T1. Four systems are compared: baseline amplitude rule, K, K+B (B veto) and the primary system **K+ID**, whose identity model uses the other participants' S1 blocks as background and leaves the attacker of each attempt out of the background and the threshold (a participant needs 5 others for an identity model; attempts without one are left out of the K+ID rates): FRR, FAR-T1, FAR-T2, failure to acquire / enroll, SPRT decision time, and AUC/EER by threshold sweep (labelled optimistic). 95 % intervals come from a participant bootstrap (T2 pairs weighted by both participants). Sensitivity: repetitions per decision and enrollment blocks. Output: `report.md`, `attempts.csv`, `metrics.json`, `roc_T1.png`, `roc_T2.png`. The CNIB September 2026 sessions are excluded.

### Dry run without the headset

`run_study.py --simulate N` does both steps; separately:

```bash
python analysis/simulate_cohort.py --participants 20 --out data/sim_cohort
python analysis/evaluate.py --logs data/sim_cohort --out results/sim_eval
```

Simulated participants differ in P300 latency, width, amplitude, topography, an individual N2 and noise, with day-to-day variation, and follow the ethics protocol (S1: 5 valid enrollment blocks; S2/S3: 2 genuine blocks + one naive impostor attending 3 other symbols or none, in random order). 5 % of blocks get a defect (flat channel, noise bursts, shifted markers) to exercise the quality gate. Everything is saved with the real session schema (device `SimulatedParticipant`, ground truth in `truth.json`) and the report is stamped **SIMULATED DATA**: it tests the analysis, it is not a result of the system.

## Key parameters

| Where | Parameter | Default | Effect |
|---|---|---|---|
| `neurolock/signal_processing.py` | `AUTH_THRESHOLD_UV` | 1.5 µV | Minimum positive ΔP300 for GRANT |
| `neurolock/signal_processing.py` | `MIN_EPOCHS` | 5 | Min clean epochs per class |
| `neurolock/signal_processing.py` | `EPOCH_DURATION_S` | 0.800 s | Post-stimulus window |
| `neurolock/stimulus_runner.py` | `TARGET_REPEATS` | 5 | Repetitions per password image (SNR ∝ √N) |
| `neurolock/stimulus_runner.py` | `SOA_S` | 0.500 s | Stimulus onset asynchrony |
| `neurolock/hardware.py` | `SAMPLE_RATE` | 250 Hz | Unicorn native rate — do not change |
| `neurolock/brain_engine.py` | `BUFFER_SECONDS` | 120 s | Ring buffer span |

---

## Electrode placement (10-20 system)

```text
         Fz (ch 0)
    C3 (ch 1)  C4 (ch 3)
         Cz (ch 2)  ←─ P300
    PO7 (ch 5)  PO8 (ch 7)
         Pz (ch 4)  ←─ P300
         Oz (ch 6)  ←─ P300
```

P300 detection uses **Cz/Pz/Oz**; the classifiers (K, identity) use all 8 channels.

| Error | Meaning | Fix |
|---|---|---|
| Code 1 | Device not found | Check Bluetooth/dongle and serial |
| Code 7 | Acquisition already running | `StopAcquisition()` or reboot headset |
| Flat signal | Electrode contact lost | Re-gel and re-seat |

---

## Team

### Research and development

The P300 authentication research and the current system:

- [Aaron Emmanuel Hernández Rodriguez](https://github.com/AaronHero03)
- [Andrés Guzmán Pérez](https://github.com/andyys27)
- [Diego Martín Lizárraga Sánchez](https://github.com/DiegoLizarraga)
- [Victor André Velázquez Salcido](https://github.com/Victor-123321)

### Br41n.IO Hackathon team

The project started at the **Br41n.IO Hackathon** with team **SOUDE**:

- [Aaron Emmanuel Hernández Rodriguez](https://github.com/AaronHero03)
- [Angel Landin Lopez](https://github.com/AngelLandin)
- [Victor André Velázquez Salcido](https://github.com/Victor-123321)
- [Andrés Guzmán Pérez](https://github.com/andyys27)
- [Jesús Emiliano Hernández Montalvo](https://github.com/EmiMon-456)
- [Diego Huitron Padilla](https://github.com/Huitr0n)
- [Osvaldo Daniel Franco Palafox](https://github.com/Osva-Franco)
- [Aldo Emiliano Galván Gómez](https://github.com/Soy3miliano)
- [Diego Martín Lizárraga Sánchez](https://github.com/DiegoLizarraga)
- Kimberly Chihiro Camarillo Paredes

---

## License

The code is released under the [MIT License](LICENSE), © 2026 the Soude contributors (the authors in the git history; see also [Team](#team)).

Not covered by the MIT License:

- The fonts in `assets/fonts/` (Orbitron, Share Tech Mono) are third-party and licensed under the [SIL Open Font License 1.1](assets/fonts/OFL.txt).
- Recorded EEG, session logs, templates and results are participant data under the ethics protocol. They are not part of the repository and are not licensed for redistribution.
