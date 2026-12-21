# KS² — Timing-Closed Two-Bank Neural Decoder

**NEAT Open Hardware Challenge | SkyWater 130 nm | 3 × 80 SNN + two 20-wide filter banks**

Our submission is a complete neural decoding system that combines a spiking neural network, two directional filter banks, a joint velocity readout, and a reproducible training-to-RTL pipeline. Our goal was to achieve high decoding accuracy while meeting the physical design constraints of the challenge. We focused on making the architecture timing-safe, incorporating hardware activity into training, and making the filter-bank width configurable.

We built on Hyper Grey's directional readout architecture and earlier community designs (see [Attribution and license](#attribution-and-license)).

The resulting decoder achieves a mean test R² of **0.7756 at 7.473 µW**, with positive setup and hold slack and zero reported DRC violations in our local run of the official flow.

## Results at a glance

| Metric | Our result |
|---|---:|
| Mean test R² | **0.7756** |
| Mean power | **7.473 µW** |
| Worst post-route hold slack | **+0.065 ns** |
| Worst setup slack | +114 ns |
| DRC violations | 0 |
| Cell count | 262,971 |
| Target clock period | 200 ns |
| Target utilization | 20% |
| Real-time processing | Met in every measured bin |

These are our local measurements using the official challenge flow, not an independently confirmed organizer evaluation of this submission.

## Decoder architecture

Our decoder estimates two-axis finger velocity every 4 ms from events recorded on 96 electrodes. It combines three 80-neuron spiking network members with two independently trained filter banks, each with a projection width of 20. A joint readout combines their features into velocity predictions.

```mermaid
flowchart LR
    I[96 electrode inputs] --> S[3 x 80 spiking network]
    I --> A[Filter bank A]
    I --> B[Filter bank B]
    S --> R[Joint readout]
    A --> R
    B --> R
    R --> O[X and Y velocity]
```

One circuit serves all three recording sessions. Session-specific input projections, spiking biases and output weights are loaded through the configuration port. The per-axis affine constants are stored in `submission.json`. The implementation uses hardwired weights and flip-flops rather than SRAM.

## Design and engineering improvements

### 1. Fixing post-route hold timing through clock-gate restructuring

Getting the complete decoder through physical design was our biggest engineering challenge.

**The problem.** Our starting three-bank directional readout failed hold timing at the fast corner in local runs. Repeated flow retries and changes to the hold margin did not resolve the failure. The organizers' December 20 evaluation of Hyper Grey's two three-bank entries also did not produce an accepted layout, according to the original submission notes.

We traced our failure to the filter-bank configuration registers in `rtl/neat_fb.v`. Each configuration row used one integrated clock gate (`u_icg_row`) to drive 80 flip-flops. Those registers were spread across the die, creating a long clock net with excessive insertion delay. The resulting worst post-route hold slack was −0.79 ns. Pre-route hold repair did not resolve the routing-dependent clock imbalance.

**Our solution.** Instead of clocking an entire row with a single gate, we divide each row into five groups of four projection lanes. Each group contains 16 flip-flops and receives its own clock gate. This reduces the physical span and load of each gated clock net while retaining the original configuration behavior.

We also preserve the two-level write-gating hierarchy. An intermediate implementation with one-level row gating removed the long row nets but still failed hold timing: the configuration registers and the downstream registers were now at different clock-gate depths. Keeping the write gate above the smaller row gates restores the matching two-level hierarchy of the launch and capture paths.

```mermaid
flowchart TD
    subgraph Before[Original configuration row]
        W1[Write clock gate] --> G1[Single row gate]
        G1 --> F1[80 flip-flops across die]
    end
    subgraph After[KS2 configuration row]
        W2[Write clock gate] --> Q1[Quad gate 0]
        W2 --> Q2[Quad gate 1]
        W2 --> Q3[Quad gate 2]
        W2 --> Q4[Quad gate 3]
        W2 --> Q5[Quad gate 4]
        Q1 --> F2[16 flip-flops]
        Q2 --> F3[16 flip-flops]
        Q3 --> F4[16 flip-flops]
        Q4 --> F5[16 flip-flops]
        Q5 --> F6[16 flip-flops]
    end
```

**What changed in timing:**

| Configuration | Worst hold slack | Outcome |
|---|---:|---|
| Original whole-row clock gating | −0.790 ns | Fail |
| Intermediate one-level row gating | −0.260 ns | Fail |
| **Per-quad gating with preserved hierarchy** | **+0.065 ns** | **Pass** |

The final implementation improves worst hold slack by **0.855 ns** relative to our original run. At 20% utilization and a hold margin of 0.3, the layout passes locally with positive setup and hold slack and zero DRC violations. The clock-gating change preserves bit-identical outputs for the same network parameters; it does not change the decoder's mathematical operation.

The implementation is marked `KS^2` in [`rtl/neat_fb.v`](rtl/neat_fb.v).

### 2. Hardware-aware training through a spike-rate penalty

We carried over a training improvement from our first KS² submission: penalizing excessive hidden-neuron activity. Spikes trigger hardware activity, so we wanted the training objective to account for activity rather than optimize prediction accuracy alone.

Our training recipe uses:

```text
--spk_pen 0.005 --spk_target 2
```

This penalizes hidden spike activity above two spikes per bin per member. The penalty is incorporated into initial SNN training and subsequent refinement in [`pipeline/snn_train.py`](pipeline/snn_train.py) and [`pipeline/warm_grid8.py`](pipeline/warm_grid8.py).

| Training recipe | Mean test R² |
|---|---:|
| Original recipe, retrained locally | 0.7748 |
| KS² recipe | 0.7756 |

The difference is within the seed variation observed in our experiments, so we do not claim a statistically established accuracy improvement. The penalty is intended to discourage switching activity; we do not have an isolated post-route power comparison establishing its individual power benefit in this submission.

### 3. Parameterizing filter-bank projection width

We exposed the filter-bank projection width as a parameter (`FB_P` in [`pipeline/hybrid_gen.py`](pipeline/hybrid_gen.py), `NEAT_FB_P` in the RTL). This makes it easier to explore different model widths and their accuracy, area and power trade-offs without manually rewriting the architecture.

The submitted configuration retains the original width of 20. This is a design-space exploration improvement, not a claimed performance gain for the current configuration.

## Evaluation across all three sessions

We evaluated one physical layout across the three recording sessions using their respective configuration data.

| Session | Mean R² | X R² | Y R² | Power (µW) | Leakage (µW) |
|---|---:|---:|---:|---:|---:|
| `indy_20160622_01` | 0.8283 | 0.8343 | 0.8222 | 8.640 | 1.185 |
| `indy_20160630_01` | 0.6984 | 0.6105 | 0.7862 | 6.892 | 1.184 |
| `indy_20170131_02` | 0.8001 | 0.8075 | 0.7928 | 6.887 | 1.187 |
| **Mean** | **0.7756** | | | **7.473** | |

Power was measured using the challenge's `flow/measure.sh` over 5,000 test bins, with real-time processing met in every bin. Two retrains using `evaluate/regenerate.sh` produced identical files in our environment.

### Accuracy versus power

Our two-bank configuration prioritizes decoding accuracy over the lower power of one-bank hybrids operating at around 5 µW. In our experiments, removing it reduces readout R² by 0.0034 while saving approximately 2 µW. We retained both banks in this submission to prioritize accuracy.

For the highest-power session (`indy_20160622_01`), our approximate power breakdown is:

| Component | Power (µW) |
|---|---:|
| Spiking network | 2.72 |
| Filter bank A | 1.94 |
| Filter bank B | 1.97 |
| Clock latency-balancing buffers (317) | 0.79 |
| Wire, hold, slew and fan-out buffers | ~1.1 |

The breakdown is approximate, rather than an exact reconciliation of the measured 8.640 µW total.

## What we learned from physical design

The most useful lesson was that a persistent timing failure cannot always be solved by increasing a repair margin. In this design, the physical distribution of registers and the structure of the gated clock tree were the underlying issues.

Our experiments also showed why removing clock-gate levels indiscriminately can be counterproductive: reducing the depth on only one side of a timing path introduced a new clock imbalance. At the same time, deeply nested gating has a power cost. Our three-level clock hierarchy required 317 latency-balancing buffers, consuming approximately 0.6–0.8 µW. An experimental one-level hierarchy reduced that count to 200, suggesting a useful direction for future optimization rather than a feature of the submitted design.

## Reproducing the submission

The repository includes the training and RTL generation pipeline, generated session configurations and the decoder RTL. Python with PyTorch and NumPy is required.

From the repository root:

```sh
NEAT_PYTHON=/path/to/python3 pipeline/run_pipeline.sh all /path/to/data/sandbox
```

To run the stages separately:

```sh
pipeline/run_pipeline.sh train /path/to/data/sandbox
pipeline/run_pipeline.sh generate indy_20160622_01
pipeline/run_pipeline.sh generate indy_20160630_01
pipeline/run_pipeline.sh generate indy_20170131_02
```

Training and generation take approximately 23 minutes on one CPU thread in our environment. The pipeline uses fixed seeds, single-threaded CPU execution and AVX2 settings to improve reproducibility. Identical regeneration was observed locally; results across different processor families are not guaranteed to be bit-identical. The training pipeline specifies training and validation data for fitting, not the test block.

Use the [official challenge repository](https://github.com/neat-symposium/neat-open-hardware-challenge) for the external evaluation and physical design flow.

| Path | Purpose |
|---|---|
| `submission.json` | Submission configuration, RTL list and session affine constants |
| `rtl/neat_decoder.v` | Top-level decoder |
| `rtl/neat_fb.v` | Filter banks and our clock-gating changes |
| `rtl/neat_snn.v`, `rtl/neat_neuron.v` | Spiking network implementation |
| `rtl/gen/` | Generated session-specific configuration files |
| `pipeline/` | Training, fitting and RTL generation |

## Attribution and license

This submission builds on [Hyper Grey's Three-bank directional readout](https://github.com/Pulkit-10-0/hyper-grey-neat/tree/fe948f3140da8b928bf40ca221fbdccd735f38a3) (commit `fe948f3`), which in turn builds on Akshobhya's 3×80 SNN, smallwave's SNN-FB, J.d'Arc's GamAM-MLP and MASIHA's releases. These works are licensed under Apache-2.0, and their source notices are retained.

Our original changes to this foundation are the hold-safe configuration clock-gating structure, the spike-rate training penalty and the configurable projection width described above.

**Team KS²:** Krithik Sama and Kanishk Sama.

Licensed under [Apache-2.0](LICENSE).
