# Final Project: BERT-Medium Accelerator

An NPU for BERT-Medium (INT8, TFLM) on the TinyRISC-V SoC, Arty A7-100T.

## Result

Measured on the board (`make prog && make run`, key `t`).

| Item    | Value                                     |
|---------|-------------------------------------------|
| Clock   | 80 MHz                                    |
| Latency | **137 ms** per sample (11.03 M cycles)    |
| Tests   | 5 / 5 PASS, 689 ms for the 5 samples      |
| Timing  | WNS +0.134 ns, WHS +0.008 ns              |
| Area    | 48.3 k LUT, 49.7 k FF, 101 BRAM, 239 DSP  |

Area is for the whole SoC. The template software takes about 810 s per sample at 65 MHz. This design is about 5900 times faster.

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
- The NPU reads and writes DDR by itself with AXI bursts.
- A result can stay inside the NPU and feed the next layer.
- Extra ports to the CPU D-cache keep memory coherent.

**CPU** (`Platform/hw/srcs/sources_1/imports/`)

- 32 KB I-cache.
- Shorter critical paths, so the SoC runs at 80 MHz.

**Software** (`Platform/sw/project/`, `Platform/sw/tflm_patches/`)

- The kernels send whole layers to the NPU.
- A plan is built once at Prepare. It uses only the graph and the quantization parameters, never the input data.
- The output is bit-exact with the reference kernels, for any input.

## Additional Comment

- The clock is 80 MHz (`PLATFORM_CLOCK_HZ` in `Platform/sw/app/platform_config.h`).
- The model is not changed. The memory layout is not changed. `linker.ld` only gets two lines (`.sdata`, `.sbss`).
- `Platform/sw/project.mk` is committed: model, profile, 8 MB arena. A clean clone builds as is.
- The AXI interface is not changed. The block design only adds D-cache coherence ports between the NPU and the CPU.
- The CPU RTL is changed (caches and timing).
- `tflite-micro/` is not changed. All kernel changes are in `Platform/sw/tflm_patches/`.
- `Platform/sw/app/tflm_runner.cc` and `Platform/sw/project/proj_menu.cc` are the template files.

## More

- [HISTORY.md](HISTORY.md): every optimization step with its board result.
- `Platform/sw/host/`: host tools (golden model, NPU co-simulation).
- `Platform/tools/`: SoC simulation, netlist replay, board traces (`profiles/`).
- `Platform/tools/op_trace.patch`: per-node trace on the board, for debugging only.
