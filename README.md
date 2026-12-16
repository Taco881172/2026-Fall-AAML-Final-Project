# Final Project: BERT-Medium Accelerator

An NPU for BERT-Medium (INT8, TFLM) on the TinyRISC-V SoC, Arty A7-100T.

## Result

Measured on the board (`make prog && make run`, key `t`).

| Item    | Value                                     |
|---------|-------------------------------------------|
| Clock   | 95 MHz                                    |
| Latency | **97 ms** per sample (9.27 M cycles)      |
| Tests   | 5 / 5 PASS, 488 ms for the 5 samples      |
| Timing  | WNS +0.041 ns, WHS +0.006 ns              |
| Area    | 50.8 k LUT, 51.1 k FF, 127 BRAM, 240 DSP  |

Area is for the whole SoC. The template software takes about 810 s per sample at 65 MHz. This design is about 8300 times faster.

## Run

```bash
cd Platform
make prog
make run    # then press t
```

## Design

**NPU** (`Platform/hw/srcs/NPU.v`, `npu_fc.v`)

- Matrix engine for FULLY_CONNECTED and BATCH_MATMUL. 125 MAC lanes, one per token. Four weights per cycle.
- Element-wise engine for ADD, SUB, MUL, SQUARED_DIFFERENCE, MEAN, the LayerNorm tail and the attention softmax.
- The LayerNorm variance (SQUARED_DIFFERENCE) and the LayerNorm tail take two elements per cycle.
- The NPU reads and writes DDR by itself with AXI bursts.
- A result can stay inside the NPU and feed the next layer.
- The LayerNorm output is kept in a residual store: the next FULLY_CONNECTED adds it as its residual without loading it again. The LayerNorm variance reads its input in the NPU while the NPU writes that tensor to memory.
- Extra ports to the CPU D-cache keep memory coherent.

**CPU** (`Platform/hw/srcs/sources_1/imports/`)

- 64 KB I-cache.
- Shorter critical paths, so the SoC runs at 95 MHz: the forwarding select and the D-cache set index are computed one cycle early and kept in registers, subtract is one adder.
- A small iterative divider replaces the unrolled one (4 k LUTs less, which leaves room for routing).
- `Platform/hw/build_SoC.tcl` and the `.xdc` are the template files.

**Software** (`Platform/sw/project/`, `Platform/sw/tflm_patches/`)

- The kernels send whole layers to the NPU.
- A plan is built once at Prepare. It uses only the graph and the quantization parameters, never the input data.
- The output is bit-exact with the reference kernels, for any input.
- Hot functions are placed in distinct I-cache sets (`Platform/sw/runtime/hot_text.ld`, made by `Platform/tools/hot_text.py` from a simulation profile).

## Additional Comment

- The clock is 95 MHz (`PLATFORM_CLOCK_HZ` in `Platform/sw/app/platform_config.h`).
- The model is not changed. The memory layout of the model and the data is not changed. `linker.ld` gets `.sdata`, `.sbss` and an include of `hot_text.ld`, which only orders code inside `.text`.
- `Platform/sw/project.mk` is committed: model, profile, 8 MB arena. A clean clone builds as is.
- The AXI interface is not changed. The block design only adds D-cache coherence ports between the NPU and the CPU.
- The CPU RTL is changed (caches and timing).
- `tflite-micro/` is not changed. All kernel changes are in `Platform/sw/tflm_patches/`.
- `Platform/sw/app/tflm_runner.cc` and `Platform/sw/project/proj_menu.cc` are the template files.

## More

- [HISTORY.md](HISTORY.md): every optimization step with its board result.
- [docs/PROFILING.md](docs/PROFILING.md): profiling of steps 24, 32 and 35 side by side (time per group, roofline, cycle breakdown, CPU profile, timing), and what is left.
- [docs/DESIGN.md](docs/DESIGN.md): what steps 25 to 35 changed, and in which files.
- `Platform/sw/host/`: host tools (golden model, NPU co-simulation).
- `Platform/tools/`: SoC simulation, netlist replay, D-cache walker and divider testbenches, board traces (`profiles/`), `board_run.py` (program and run the test without a keyboard).
- `Platform/tools/op_trace.patch`: per-node trace on the board, for debugging only.
