# KS² · Two-bank hybrid with hold-safe clock gating

**NEAT Open Hardware Challenge | SkyWater 130 nm | mean test R² 0.7756 at 7.47 µW (our measurement)**

This decoder estimates finger velocity every 4 ms from the events on 96 electrodes. The same circuit serves the three
recordings. Each session loads its input projections, spiking biases and output weights through the configuration port.
The per-axis affine constants are in `submission.json`.

## What we took, and what we changed

The network and most of the circuit are Hyper Grey's *Three-bank directional readout*
([fe948f3](https://github.com/Pulkit-10-0/hyper-grey-neat/tree/fe948f3140da8b928bf40ca221fbdccd735f38a3), Apache-2.0).
That work builds on Akshobhya's 3×80 SNN, smallwave's SNN-FB, J.d'Arc's GamAM-MLP and MASIHA's releases, all
Apache-2.0. Their files keep their notices. We changed three things.

1. **A circuit that passes the challenge flow.** The original circuit has no accepted layout (the organisers'
   evaluation of Hyper Grey's two three-bank entries, 2026-12-20). On our machine it failed hold timing at the fast
   corner. Every hold margin and retry of the flow failed the same way. The cause
   was the configuration rows of the filter banks. One clock gate drove a whole 80-bit row (`u_icg_row`), and the
   row's flip-flops sit across the die, so its clock net was long and late (worst hold −0.79 ns after routing). Hold
   repair before routing cannot see this. Each row now has one gate per lane quad (16 flip-flops that sit together).
   Hyper Grey's two-level write gating (`u_icg_wr`, then the stager, row and word gates) is kept. A version with
   one-level row gates removed the long nets, but then failed at −0.26 ns. The rows launched one gate level earlier
   than the registers they feed (`u_icg_core`, then `u_icg_ain`), and both sides need the same depth. The change is in
   `rtl/neat_fb.v` (marked `KS^2`). The network is unchanged, and the outputs are bit-identical. The layout is
   accepted at 20 % utilisation with hold margin 0.3: worst hold slack +0.065 ns (max_ff), setup +114 ns, DRC 0,
   262 971 cells.
2. **A spike-rate penalty in the SNN training**, carried over from our first entry: `--spk_pen 0.005 --spk_target 2` in
   `snn_train.py` and `warm_grid8.py`. It penalises hidden spikes per bin above 2 per member, for power. The full
   pipeline gives a test R² of 0.7756; the original recipe, retrained on our machine, gives 0.7748. Our seed screens
   put this difference within seed noise, so we do not claim it as an accuracy gain.
3. **The projection width as a parameter** (`FB_P` in `hybrid_gen.py`, `NEAT_FB_P` in the RTL). It is set to 20 here,
   as in the original.

## Results (our machine; the official flow, one layout, three sessions)

| session | R² | x | y | power µW | leakage µW |
|---|---|---|---|---|---|
| indy_20160622_01 | 0.8283 | 0.8343 | 0.8222 | 8.640 | 1.185 |
| indy_20160630_01 | 0.6984 | 0.6105 | 0.7862 | 6.892 | 1.184 |
| indy_20170131_02 | 0.8001 | 0.8075 | 0.7928 | 6.887 | 1.187 |
| **mean** | **0.7756** | | | **7.473** | |

Power is from `flow/measure.sh` on 5 000 test bins, with real time met in every bin. Two retrains with
`evaluate/regenerate.sh` give identical files.

## Where the power goes (session 622, 8.64 µW)

| part | µW |
|---|---|
| spiking network | 2.72 (neuron registers and logic 0.78, neuron clock trees 0.43, adders 0.29, ROM 0.20) |
| filter bank A | 1.94 |
| filter bank B | 1.97 |
| clock delay buffers from latency balancing (317) | 0.79 |
| wire, hold, slew and fan-out buffers | ~1.1 |

The second filter bank is what separates this design from the one-bank hybrids at about 5 µW. It costs about 2 µW,
and the read-out loses 0.0034 R² without it.

## What we learned

- Hold failures that survive every margin come from structure. Look at which clock net is late. A gate whose
  flip-flops are spread across the die makes one, and hold repair before routing cannot fix it.
- Launch and capture registers need the same depth of clock gates. Flattening only one side moves the hold
  problem rather than removing it.
- Clock-tree synthesis balances every clock latency to the deepest gated branch. Three levels of nested gates cost
  317 delay buffers, 0.6–0.8 µW. One level everywhere cuts them to 200.

## Reproduction

```sh
NEAT_PYTHON=/path/to/python3 pipeline/run_pipeline.sh all /path/to/data/sandbox
```

It takes about 23 minutes on one CPU thread. Training is deterministic on CPU: one thread and the AVX2 settings of
`run_pipeline.sh`.

## Licence

Apache-2.0 (`LICENSE`), as the work it builds on.
