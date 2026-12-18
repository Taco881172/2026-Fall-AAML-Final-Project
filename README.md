# Final Project: BERT-Medium Accelerator

An NPU for BERT-Medium (INT8, TFLM) on the TinyRISC-V SoC, Arty A7-100T.

## Result

Measured on the board (`make prog && make run`, key `t`).

| Item    | Value                                                 |
|---------|-------------------------------------------------------|
| Clock   | 105 MHz                                               |
| Latency | **54–62 ms** per sample, input-dependent (6.24 M cycles mean, 59.4 ms) |
| Tests   | 5 / 5 PASS, **296 ms** (`31,183,254` cycles) for the 5 samples |
| Timing  | WNS +0.024 ns, WHS +0.010 ns, WPWS +0.206 ns          |
| Area    | 55.0 k LUT (87 %), 52.3 k FF, 134.5 of 135 BRAM tiles, 240 of 240 DSP |

Area is for the whole SoC. The template software takes about 810 s per sample at 65 MHz. This design is about 13,600 times faster.

A fresh clone of this commit, rebuilt and run on the board, gives the same slack and 5 / 5 PASS in 297 ms (`31,190,881` cycles): the cycle count moves by a few thousand with the path of the clone, because the firmware embeds source paths and that shifts data addresses.

## Run

```bash
cd Platform
make prog
make run    # then press t
```

## Design

**NPU** (`Platform/hw/srcs/NPU.v`, `npu_fc.v`)

- Matrix engine for FULLY_CONNECTED and BATCH_MATMUL. 125 MAC lanes, one per token, four weights per cycle (what the 32-bit AXI bus delivers), two-token-per-cycle output drain (`u_rq5` reuse with parity-swizzled `ymem` and dual-bank `rowmax`/`rowcnt`), and on-chip uniform-attention `V` column-sum requantization (`OP_CSREQ`).
- FFN down-projection with dynamic zero skipping (`S_OUTER`, `FLAGS.outer`): while the FFN up-projection writes its output, the NPU records which intermediate channels hold a non-zero value (anything other than the zero point) for at least one token (`act_idx_mem`). The down-projection then reads only the weight rows of those channels (transposed at `Prepare`) and accumulates outer products, falling back to the dense order when too many channels are active. The result is exact for any input.
- LayerNorm tail four elements per cycle (`f_4x`), with the requantization time-shared on 10 MAC pairs' DSP48E1s (`npu_mac_pair_shared`).
- Element-wise engine for ADD, SUB, MUL, SQUARED_DIFFERENCE, MEAN, the LayerNorm tail and the attention softmax, plus row-base-offset gathered embedding accumulation (`CFG_EW_RBASE`).
- The NPU reads and writes DDR by itself with AXI bursts, merging contiguous full-width or single-row write-backs into burst streams (`y_contig`).
- A result can stay inside the NPU (X store including offset block `CFG_XW_BASE` for multi-head `P·V -> AttnOut+ResAdd`, Y store, or residual store) to feed the following layers and the full-width LayerNorms without DDR round-trips.
- LayerNorm in one pass (`FLAGS.ln1p`, step 44): the per-row table of the 256 possible squared-difference results depends only on the row's mean code, so the 256 tables of every LayerNorm are computed at `Prepare`. For each row the NPU loads that row's table from DDR (64 beats, requested two rows ahead), sums the row from the Y store while it keeps the words in a two-row delay buffer, turns the row sum into the reciprocal square root with a 7-step search over at most 127 thresholds (the second MEAN, the epsilon ADD and the RSQRT of the graph folded into one step function), and the 4-lane tail reads the row from the delay buffer. A full-width LayerNorm takes 19.8 k NPU cycles instead of 39.1 k. 15 of the 17 LayerNorms of an inference run this way. The two-pass path (`FLAGS.tbl`: the table built on-chip per row, on two lanes) is still there for a LayerNorm the one-pass job cannot take; the two LayerNorms of the last encoder block, which compute row 0 only, use it.
- Only the degenerate softmax of this model (every `exp()` below the row maximum is 0, decided from the quantization parameters at `Prepare`) runs on the NPU (`OP_SMDEG`). The general two-pass softmax is switched off in the RTL since step 45 (`SM_EN = 0`); a softmax that is not degenerate takes the CPU path.
- Extra ports to the CPU D-cache keep memory coherent in hardware.
- Not in use: the 4-lane Canonical Huffman weight stream decoder of step 41 is switched off since step 43 (`WCOMP_EN = 0` in `npu_fc.v`, `NPU_WCOMP_ENABLE 0` in `npu_api.h`). It did not save cycles, because the MAC array takes four weights per cycle, the same as the AXI bus, and it cost 2.7 k LUTs.

**CPU** (`Platform/hw/srcs/sources_1/imports/`)

- 64 KB 2-way I-cache (with BRAM tag/valid arrays) and 32 KB 2-way D-cache.
- Pipeline and datapath changes that close timing at 105 MHz (`9.524 ns` period) with the unmodified template `build_SoC.tcl` (the CPU RTL is the one of step 39; steps 40 to 45 changed only the NPU and the software):
  - Replicated single-LUT6 `redirect_flush` cones and a dedicated branch/JALR target adder (`Backend_top.v`, `BranchUnit.v`, `PipelineCtrl.v`).
  - Pre-registered D-cache byte address (`d_cache_daddr_r`) and 1-cycle `CL_PREP` dirty-line clean stage (`dcache_pro.v`).
  - Instruction-register `clear` decoupled via `ID_pc_valid_out` gating in `Decode.v` (`ID_Reg.v`).
  - Replicated 2-bit forwarding select registers (`ForwardUnit.v`), single-adder subtract (`ALU.v`), 3-LUT6 radix-4 barrel shifter (`ALU_barrel_shifter.v`), and natively packed 2-cycle `DSP48E1` multiplier (`DSP_Multiplier.v`).
  - Compact 19-cycle radix-4 iterative divider (`Divider.v`).
- `Platform/hw/build_SoC.tcl` and the `.xdc` constraints are identical to the template files.

**Software** (`Platform/sw/project/`, `Platform/sw/tflm_patches/`)

- Kernels dispatch full layers and fused chains (10-node LayerNorm groups, FC + residual ADD, attention score-to-value chains, single-pass transposed `K` projections, and `NPU_VEC_COL` + `CFG_EW_RBASE` repeated-token batching on gathered Embedding `ADD`) to the NPU.
- The embedding sum of the rows that gather table row 0 (`[PAD]`) does not depend on the input: those rows are computed at `Prepare` and an inference whose token list ends in a run of them loads them into the NPU instead of computing them (step 44). Any other token list takes the path of step 41.
- The interpreter loop keeps, per node, its output tensor in a small array, so that a skipped node (dead, or done by an earlier node's NPU job) costs no read of the node itself; the graph plan keeps a tensor's state in one 16-byte record (step 44).
- Mathematically equivalent dynamic skipping and partial-row execution (`[CLS]` row 0 in the final encoder block, zero-copy `STRIDED_SLICE`, uniform-attention `V` column-sum shortcut, and DDR residency cache-walk bypass promises).
- Every output is bit-exact with the reference TFLM kernels for **any** input (verified across public cases and randomized hidden-like inputs).
- Hot functions are placed in distinct I-cache sets (`Platform/sw/runtime/hot_text.ld`, generated by `Platform/tools/hot_text.py`).

## Prepare / AllocateTensors Preprocessing

The TA asked that work done at `Prepare` be listed in the README. The following is done once, during `AllocateTensors()` / kernel `Prepare()`, outside the timed `Invoke()`. All of it depends **only** on the model graph, the constant weights and the quantization parameters, never on the input data:

1. **Quantization Parameters & Lookup Tables**:
   - Precomputes 256-entry INT8 lookup tables for `RSQRT`, `TANH`, scalar-constant `ADD`/`MUL`, attention `MUL`/`ADD` chains, and `SOFTMAX` (`exp` tables and, for the degenerate softmax, the result for each possible number of tied row maxima).
   - Precomputes `MEAN` row-sum threshold/bucket tables and `FULLY_CONNECTED` per-channel bias + requantization multiplier/shift parameter vectors for DMA by the NPU.
2. **Static Graph Plan (`Platform/sw/project/graph_plan.cc`)**:
   - **Degenerate constant-scalar detection**: Evaluates scalar-constant INT8 `MUL` over all 256 possible int8 inputs (`-128..127`) using the reference kernel; if all 256 inputs quantize to the exact same constant (`MarkUniformOutput`), marks upstream nodes whose outputs have no other live consumers as dead (`IsDead`).
   - **Backward needed-prefix analysis**: From constant-index `STRIDED_SLICE` nodes (selecting row 0 `[CLS]` at the end of the final encoder layer), propagates the required byte prefix (`NeededPrefix`) backward across row-local operators so only needed rows are computed.
   - **Structural pattern recognition**: Identifies `FULLY_CONNECTED + residual ADD` pairs (`YStoreKeepCandidate`), `BATCH_MATMUL` split/merge `RESHAPE`/`TRANSPOSE` chains (`SplitRoleOf`, `MergeEndOf`, `SetTransposedBuffer`), 6-op attention chains (`RoleOf`), and 10-node LayerNorm groups (`LnGroupStart`). Whether a uniform attention lets the `V` projection be replaced by its column sums is decided at run time, in `fully_connected.cc` (`npu_fc_colsums_supported`).
3. **Pre-Assembled Fast-Node & LayerNorm Group Descriptors (`Platform/sw/project/fast_node.cc`, `PlanFinished`)**:
   - At the end of `AllocateTensors()`, assembles reusable NPU job descriptors and runtime guard conditions for all 17 LayerNorm 10-node groups (`GroupRun`) and lightweight LUT/scalar ops (`fastnode::Run`), avoiding first-`Invoke()` setup overhead while checking all runtime preconditions on every `Invoke()`.
4. **FFN Down-Projection Weight Transpose (`Platform/sw/project/graph_plan.cc`, `npu_outer_add` in `Platform/sw/project/npu_api.h`)**:
   - At the end of `AllocateTensors()` (`Finalize()`), for every FFN down-projection `FULLY_CONNECTED` whose input comes from the up-projection (weight zero point 0, input zero point known from the graph), copies its constant INT8 weights transposed (`[accum][out]`, 32x32-byte tiles) into the `.noinit` weight pool, so that the NPU can fetch the weight row of each active intermediate channel as one contiguous burst. Which channels are active is decided at run time by the NPU from the actual activations; the transpose itself depends only on the constant weights.

5. **LayerNorm One-Pass Tables (`Platform/sw/project/fast_node.cc`, `BuildOnePass`, step 44)**:
   - For each of the LayerNorm groups assembled in item 3, evaluates the group's own `SQUARED_DIFFERENCE` element function for all 256 x 256 (mean code, x) pairs into a 64 KB table (identical parameter sets share one table), and folds the second `MEAN`'s thresholds, the epsilon `ADD`'s 256-entry table and the `RSQRT`'s 256-entry table into at most 127 (threshold, value) steps. The tables are written back to DDR once; the NPU reads them at run time. A group whose `RSQRT` is undefined for some variance code, or that needs more than 127 steps, keeps the two-pass path.

6. **Embedding Rows of Table Row 0 (`Platform/sw/project/fast_kernel.h`, `PlanGatheredAdd`, step 44)**:
   - When an `ADD` has one operand gathered from a constant table and the other operand constant, evaluates the node's own element function for table row 0 against every row of the constant operand (125 x 512 results and their row sums), and, for the LayerNorm that reads the result, the first `MEAN`'s value of each of those rows. At run time they are used only for a trailing run of index 0 in the token list, after checking table, operand, shape and parameters.

Not active: the Canonical Huffman encoding of the FC weights at `Prepare` (step 41) is switched off since step 43 (`NPU_WCOMP_ENABLE 0`); no weight is encoded.

## Additional Comment

- The clock is **105 MHz** (`PLATFORM_CLOCK_HZ` in `Platform/sw/app/platform_config.h`, in 5 MHz steps). The design fills the device (99.5 % of the slices, 99.6 % of the BRAM, every DSP); the slack is small (WNS +0.024 ns) and a clean clone rebuilt with Vivado 2024.1 reproduces it.
- The model is the template's `bert_medium_int8.tflite`, unchanged: no custom model, so there is no extra `.tflite` or `.h` to upload. `linker.ld` keeps the template's memory regions and gets `.sdata`, `.sbss`, a `.noinit (NOLOAD)` section (the pool of transposed FFN down-projection weights filled at `Prepare`, aligned to 4 KB; it adds 0 bytes to `main.bin`), and an include of `hot_text.ld`, which only orders code inside `.text`.
- FULLY_CONNECTED and BATCH_MATMUL run on the NPU. The NPU calls are made from `Platform/sw/tflm_patches/tensorflow/lite/micro/kernels/fully_connected.cc` and `batch_matmul.cc` (descriptors at `Prepare`, NPU instructions at `Eval`), which the TA confirmed is fine; `kernels/internal/reference/batch_matmul.h` and `integer_ops/fully_connected.h` are patched as well.
- The time of a sample depends on its input since step 42 (the FFN down-projection skips the intermediate channels that are zero for every token, and a trailing run of `[PAD]` tokens is loaded instead of computed). Both are decided at run time from the actual data and the output is the same as the reference for any input.
- `Platform/sw/project.mk` is committed: model, profile, 8 MB arena, nothing else. A clean clone builds as is.
- The AXI interface, the number of AXI masters and slaves, the memory map, the `.xdc` files, `build_SoC.tcl` and the performance counters (`CSR.v`) are the template's. The block design only adds the D-cache coherence ports between the NPU and the CPU (the clock values stored in it are rewritten by `build_SoC.tcl` from `platform_config.h` at build time).
- The CPU RTL is changed (caches, pipeline timing, shifter, multiplier, divider).
- `tflite-micro/` is not changed. All kernel changes are in `Platform/sw/tflm_patches/`.
- `Platform/sw/app/tflm_runner.cc`, `Platform/sw/project/proj_menu.cc` and the Makefiles are the template files; `make prog`, `make run` and the menu work as in the template. Of the other template sources, `Platform/sw/project/tflm_ops.cc` gets one call that sets up the NPU before the interpreter is built.

## More

- [HISTORY.md](HISTORY.md): every optimization step with its board result.
- [docs/PROFILING.md](docs/PROFILING.md): full profiling of the team version (step 24) and step 32, side by side, with the roofline and time-breakdown charts.
- [docs/DESIGN.md](docs/DESIGN.md): what steps 25 to 41 and steps 44 to 45 changed, and in which files.
- `Platform/sw/host/`: host tools (golden model, NPU co-simulation).
- `Platform/tools/`: SoC simulation, netlist replay, D-cache walker and divider testbenches, board traces (`profiles/`), `board_run.py` (program and run the test without a keyboard).
- `Platform/tools/op_trace.patch`: per-node trace on the board, for debugging only.
