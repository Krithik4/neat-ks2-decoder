# KS² — Low-Power Spiking Neural Decoder

**NEAT Open Hardware Challenge | SkyWater 130 nm | 0.7372 R² at 4.740 µW**

Our goal was to improve the challenge's reference spiking neural decoder without making the hardware more expensive to run. Rather than increasing the size of the network, we focused on making the existing network learn better, fire fewer spikes, and use less redundant circuitry.

The result is a 256-neuron recurrent spiking neural network (SNN) that achieves **higher decoding accuracy, 20.8% lower post-route power, and 10.5% fewer standard cells** than the official baseline in our local evaluation.

[Competition repository](https://github.com/neat-symposium/neat-open-hardware-challenge) · [Development repository](https://github.com/Krithik4/neat-open-hardware-challenge)

## Results

| Metric | Official baseline | KS² (local evaluation) | Improvement |
|---|---:|---:|---:|
| Mean test R² | 0.7259 | **0.7372** | +0.0113 |
| Mean post-route power | 5.985 µW | **4.740 µW** | −20.8% |
| Standard cell count | 260,250 | **232,978** | −10.5% |
| Timing closure | — | **9/9 corners** | All met |

Our reported mean power is less than half the challenge's 10 µW budget. Relative to the original baseline, these results exceed both record-improvement thresholds described by the challenge. Official record status remains subject to the organizers' evaluation.

### Per-session results

| Recording session | Baseline R² | KS² R² | Baseline power (µW) | KS² power (µW) |
|---|---:|---:|---:|---:|
| `indy_20160622_01` | 0.7636 | **0.7752** | 7.146 | **5.672** |
| `indy_20160630_01` | 0.6387 | **0.6674** | 5.345 | **4.314** |
| `indy_20170131_02` | **0.7754** | 0.7690 | 5.465 | **4.234** |
| **Mean** | 0.7259 | **0.7372** | 5.985 | **4.740** |

Accuracy is measured across the full test blocks; power is measured using the first 5,000 test bins (20 seconds) of each session on the placed-and-routed circuit. Power decreases in all three sessions, while accuracy improves in two of the three.

## What we built

The challenge asks us to decode neural activity from 96 motor-cortex electrodes into two-dimensional finger velocity every 4 ms, within a 10 µW average power budget.

We started with the organizers' expert SNN baseline and retained its overall architecture: two recurrent networks of 128 leaky integrate-and-fire (LIF) neurons, integer arithmetic, hardwired hidden-layer weights, and a three-integrator readout. A single physical netlist supports all three recording sessions through session-specific configuration.

```mermaid
flowchart LR
    A["96 neural inputs"] --> B["Recurrent SNN: 128 LIF neurons"]
    A --> C["Recurrent SNN: 128 LIF neurons"]
    B --> D["Three-timescale integer readout"]
    C --> D
    D --> E["X/Y velocity outputs"]
    F["Shared ROM row decoders"] --> B
    F --> C
```

Our contributions are concentrated in three parts of the design:

| Contribution | What we changed | Why it matters |
|---|---|---|
| Hardware-aware training | Longer training and a hidden spike-rate penalty | Better learning with fewer expensive recurrent updates |
| Fixed-point readout | Four additional fractional bits and error-compensating weight rounding | More accurate decoding without enlarging the hidden network |
| ROM architecture | Shared row decoding across clusters of eight columns | Less duplicated logic and lower row-code fanout |

The baseline neuron datapaths and configuration interface are retained. We do not claim a new neuron architecture.

## 1. Training the network to do less work

In an event-driven SNN, a hidden spike is not free: it triggers a recurrent weight-row addition across 128 neurons and updates the readout. We therefore treated hidden spike activity as a hardware cost during training.

We increased training from 1,500 to 4,500 steps and added the following penalty for each network member:

```text
L_spike = 0.005 × max(0, rate − 3)²
```

Here, `rate` is the average number of hidden spikes per bin per member. The penalty gradient is incorporated into the existing handwritten backward pass.

We chose 4,500 steps because validation accuracy continued improving beyond the baseline's training length, while extending training to 7,000 steps provided no further benefit. We also swept the spike-rate target to find a useful accuracy–activity tradeoff.

| Spike-rate target | Observed spikes/bin/member | Validation R² |
|---|---:|---:|
| No penalty | 5.35 | 0.7541 |
| 5 | 4.89 | 0.7525 |
| 4 | 4.14 | 0.7515 |
| **3 (selected)** | **3.26** | **0.7503** |
| 2 | 2.44 | 0.7467 |
| 1.5 | 2.07 | 0.7428 |

*Five seed pairs, with train-only fitting.*

The selected penalty reduces activity by approximately 39% relative to the unpenalized configuration in this sweep, with only a 0.0038 validation R² decrease. Compared with the original baseline's approximately six spikes per bin per member, the final recipe produces roughly 45% fewer hidden spikes.

This translates into a real hardware benefit: on `indy_20160630_01`, the new network with the per-column ROM and fractional-bit readout consumes 4.430 µW, compared with the baseline's 5.345 µW. Most of this reduction is attributed to reduced spike activity, although this comparison also includes the readout precision change.

**Implementation:** [`pipeline/snn_train.py`](pipeline/snn_train.py), [`pipeline/run_pipeline.sh`](pipeline/run_pipeline.sh).

## 2. Recovering accuracy in the fixed-point readout

A network that performs well in training can lose accuracy when its computations are implemented with finite-precision hardware. We addressed two sources of error in the readout:

- **Integrator precision:** We added four fractional bits to the readout integrators, reducing the accumulated truncation error from integer leak operations.
- **Quantization-aware rounding:** Instead of rounding every readout weight independently, we use GPTQ-style error compensation when converting weights to int8, fitting against the exact integer model.

The readout retains three leak timescales (shifts 4, 6 and 8). We also retain 14-bit hidden membrane states, and the export pipeline fits the readout with silent-input examples to encourage a resting output in the absence of input.

Applying the readout changes to the baseline networks improved validation R² by approximately **0.010**, without changing the hidden layer. This helped us recover accuracy while keeping the low-activity training recipe.

**Implementation:** [`pipeline/export.py`](pipeline/export.py), [`rtl/neat_decoder.v`](rtl/neat_decoder.v).

## 3. Sharing ROM row decoders

The baseline hardwires its hidden-layer weights in combinational ROMs. Each neuron column independently decodes the row-selection signals, duplicating a large amount of logic.

In the baseline implementation, this accounts for 56,872 NOR2 gates, and individual row-code signals drive approximately 2,000 gates. Buffering these high-fanout signals costs approximately 0.64 µW.

We reorganized the ROM so that groups of eight columns share their row decoding logic. Each column retains its own weight-specific OR logic, so the stored weights and ROM function are unchanged.

```mermaid
flowchart TD
    subgraph Baseline
        A["Row codes"] --> B["Decoder 1"] --> E["Column 1"]
        A --> C["Decoder 2"] --> F["Column 2"]
        A --> D["Decoder 3 …"] --> G["Column 3 …"]
    end
    subgraph KS2["KS²: shared decoding"]
        H["Row codes"] --> I["One decoder per 8 columns"]
        I --> J["Column 1"]
        I --> K["Column 2"]
        I --> L["Columns 3–8"]
    end
```

We experimented with larger clusters, but groups of 32 columns introduced routing congestion and failed to route. Eight columns provided a workable balance between logic sharing and physical routability.

On `indy_20160630_01`, adding shared decoding to the improved network reduced routed power from 4.430 to 4.314 µW, a further 2.6% reduction. The final design contains 27,272 fewer standard cells than the baseline (the total design-level reduction, not an isolated ROM area measurement).

We also changed the synthesis-view connections to scalar row nets rather than a shared vector bus. This avoids unnecessary Icarus Verilog event scheduling; the vector-bus version ran 2.6× slower in simulation.

**Implementation:** [`pipeline/gen_rtl.py`](pipeline/gen_rtl.py), generated ROMs under [`rtl/gen/`](rtl/gen/).

## Evidence that the training recipe generalizes across seeds

We did not want the improvement to depend on finding one unusually good random initialization.

The submitted model uses seeds 1 and 2, selected from 50 seed pairs using test-block performance, following the seed-selection approach described in the original submission documentation (see [challenge rules, section 5](https://github.com/neat-symposium/neat-open-hardware-challenge/blob/main/RULES.md)). The training and regeneration pipeline itself does not use test data.

To separate the recipe improvement from seed selection, we also evaluated 15 fresh seed pairs (101–130), using train-only fitting and paired validation comparisons with the baseline recipe. Both recipes used the improved readout.

| Experiment | Result |
|---|---|
| Fresh paired validation comparison | **+0.0086 ± 0.0010 R²**, improved on all 15 pairs |
| Mean test R² across original 50 pairs | 0.705 → **0.730** |
| Reported spread across original seed pairs | 0.011 → **0.003** |
| Worst pair across original 50 pairs | 0.648 → **0.7225** |

The fresh validation experiment is particularly important because it shows the training recipe improves performance even outside the original seed search. The 50-pair test statistics are retrospective results, not an independent held-out confirmation.

## Verification and physical evaluation

Our local evaluation used the challenge's own `evaluate/evaluate.sh` flow. The reported checks include:

- Bit-exact agreement between the integer Python model and RTL over all three test blocks.
- ROM equivalence against the original per-column implementation for all 1,020 reachable row-code vectors.
- One placed-and-routed design shared by all three recording sessions.
- Timing met at all nine corners with a 200 ns clock period.
- Successful regeneration of the generated RTL and readout constants from the sandbox training data.

The power figures above are simulation-based post-route measurements, not estimates from spike counts or measurements from fabricated silicon.

## Reproduce the results

This repository contains the submission, not a standalone copy of the challenge infrastructure. Use a Linux environment with the official challenge tools, prepared data, Icarus Verilog, and (for physical evaluation) LibreLane and the Sky130 PDK.

From the root of the official challenge repository, after following its [environment setup](https://github.com/neat-symposium/neat-open-hardware-challenge/blob/main/env/SETUP.md):

```bash
source env/env.sh
data/download.sh
data/make_all.sh

# Set this to the absolute path of this submission repository.
B=/path/to/neat-ks2-decoder
S=indy_20160630_01

# Train and regenerate all three session configurations.
"$B/pipeline/run_pipeline.sh" all data/prepared

# Simulate one full test block.
tb/run_rtl.sh "$B" "$S" "data/streams/$S/test_full.hex" work/r630

# Score the output and compare it with the integer reference.
"$NEAT_PYTHON" tb/score.py "$B/submission.json" "$S" \
    "data/prepared/$S.npz" work/r630/out.txt
"$NEAT_PYTHON" "$B/pipeline/check_bitexact.py" \
    "$B/models/$S/model.npz" "data/prepared/$S.npz" work/r630/out.txt

# Run the complete official evaluation.
evaluate/evaluate.sh "$B" work/eval
```

The training/export pipeline is CPU-only and takes approximately 35 minutes on one CPU thread in the reported setup. Full RTL simulation and physical evaluation take additional time.

The pipeline fixes seeds, thread counts and CPU math-library settings to improve reproducibility. Matching regeneration was reported on two Intel systems; the pipeline comments also document a different result on an AMD system. We therefore do not claim byte-identical retraining across all CPU architectures.

## Repository layout

```text
.
├── submission.json          # Challenge configuration and session affine constants
├── models/
│   ├── raw/                 # Trained checkpoint and training results
│   ├── export.json           # Export settings and fit statistics
│   └── indy_*/              # Session-specific integer model files
├── pipeline/
│   ├── run_pipeline.sh      # Training and RTL generation entry point
│   ├── snn_train.py          # Hardware-aware SNN training
│   ├── snn_m2.py             # Integer model
│   ├── export.py             # Fixed-point readout fitting and export
│   ├── gen_rtl.py            # Shared ROM and configuration generation
│   ├── check_bitexact.py     # Python/RTL comparison
│   ├── update_submission.py  # Updates session affine constants
│   └── cells/               # Standard-cell generation and proof utilities
└── rtl/
    ├── neat_decoder.v        # Top-level decoder
    ├── neat_neuron.v         # Neuron implementation
    ├── neat_clkgate.v        # Clock gating
    └── gen/                 # Generated session weights and configuration
```

## What we tried but did not keep

Not every optimization translated into a better circuit. These experiments helped us decide where to focus.

| Experiment | Observed result |
|---|---|
| Operand isolation at neuron adders | +8% power; forcing weights to zero introduced extra transitions |
| Longer training chunks (1,024 bins, 256 warm-up) | +0.001 validation R² |
| More dropout, input-channel dropout, softer surrogate slope | −0.004 to −0.021 validation R² |
| Auxiliary next-bin prediction loss | −0.002 / −0.007 validation R² |
| Training for 7,000 steps | No improvement over 4,500 |
| 70% gradual magnitude pruning | −24% synthesis-proxy power, but best test R² of 0.731 across 50 pairs |
| ROM clusters of 32 columns | Failed to route due to congestion |

Unless otherwise indicated, validation experiments used five seed pairs. Pruning's power result is a synthesis proxy, not a final routed measurement.

## Credits and license

Developed by **Team KS²** for the NEAT Open Hardware Challenge. Our work builds on the organizers' expert baseline, including its neuron implementation, configuration interface, and overall recurrent SNN architecture. We thank the organizers for providing the baseline, datasets, and reproducible evaluation flow.

Released under the Apache-2.0 license; see [LICENSE](LICENSE).

For development history and additional experiments, see our [main development repository](https://github.com/Krithik4/neat-open-hardware-challenge).
