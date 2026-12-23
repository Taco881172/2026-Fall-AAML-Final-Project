# Final Project: BERT-Medium Accelerator

An NPU for BERT-Medium (INT8, TFLM) on the TinyRISC-V SoC, Arty A7-100T.

## Result

Measured on the board (`make prog && make run`, key `t`).

| Item    | Value                                                 |
|---------|-------------------------------------------------------|
| Clock   | 125 MHz                                               |
| Latency | **36–42 ms** per sample, input-dependent (4.98 M cycles mean, 39.9 ms) |
| Tests   | 5 / 5 PASS, **199 ms** (`24,920,468` cycles) for the 5 samples |
| Timing  | WNS +0.045 ns, WHS +0.005 ns, WPWS +0.206 ns          |
| Area    | 53.6 k LUT (84.5 %), 51.4 k FF, 134.5 of 135 BRAM tiles, 240 of 240 DSP |

Area is for the whole SoC. The template software takes about 810 s per sample at 65 MHz. This design is about 20,300 times faster.

The cycle count moves by a few thousand with the path of the clone, because the firmware embeds source paths and that shifts data addresses.

## Run

```bash
cd Platform
make prog
make run    # then press t
```

## Design

**NPU** (`Platform/hw/srcs/NPU.v`, `npu_fc.v`)

- Command list (`LIST`, steps 46 and 50): from the first encoder layer to the classifier (graph nodes 17 to 356) the NPU fetches its own instructions from DDR into a 64-entry (`512 B`) on-chip list buffer (`RAM64M`, with 1-cycle same-page jumps and inline forward branches) and runs them without the CPU. The list holds register writes, job starts, D-cache coherence operations and conditional jumps on three facts the NPU finds itself: too many active FFN channels, channel overflow, and an attention head that is not uniform. The CPU's share of an inference drops from about 0.66 M to about 0.03 M cycles.
- Uniform attention heads (step 46): when every row of a head's scores is one repeated value, the softmax and `P·V` are skipped and the context comes from the column sums of `V` (`OP_CSREQ` into the X store of every lane). Decided by the NPU at run time; exact for any input.
- The `Q`, `K` and `V` projections are written to DDR while their weights stream in (`FLAGS.wb_overlap` for FC, step 46).
- Matrix engine for FULLY_CONNECTED and BATCH_MATMUL. 125 MAC lanes, one per token, four weights per cycle (what the 32-bit AXI bus delivers), two-token-per-cycle output drain (`u_rq5` reuse with parity-swizzled `ymem` and dual-bank `rowmax`/`rowcnt`), **four-token-per-cycle `Q·K^T` attention score drain** (`f_fc4`, reusing idle `u_rq4`/`u_rq4b`, `wsx_b_mem` offset cache, 4-bank `rowmax`/`rowcnt`, and `oc[1]^row[3]` swizzled `ymem0..3`, step 50), hardware `S_BIAS` skip when `B_PTR == 0` (attention score/context matmuls and bias-less FCs, step 49), exact `wfin_busy` drain termination (step 50), and on-chip uniform-attention `V` column-sum requantization (`OP_CSREQ`).
- FFN down-projection with dynamic zero skipping (`S_OUTER`, `FLAGS.outer`): while the FFN up-projection writes its output, the NPU records which intermediate channels hold a non-zero value (anything other than the zero point) for at least one token (`act_idx_mem`). The down-projection then reads only the weight rows of those channels (transposed at `Prepare`) and accumulates outer products, falling back to the dense order when too many channels are active. The result is exact for any input. Since steps 47, 49 and 50 it works on 128 output channels at a time in two banks (one is written out while the next one is computed), buffers 8 channel groups (`wbuf0..3` `{grp[2:0], word[4:0]}`, 0 extra BRAMs) with 0-wait `O_GRP_WAIT -> O_MAC` group handoff and 1-channel/cycle pipelined `OAR_SCAN`, and merges up to eight neighbouring active channels (`256` beats) into one AXI burst across 4 KB-aligned weight blocks; the intermediate channels are ordered offline from synthetic random-token co-activation statistics so that co-active channels share bursts (see Prepare, item 4).
- LayerNorm tail and element-wise `ADD` four elements per cycle (`f_4x`, steps 42 and 49), with the requantization time-shared on 10 MAC pairs' DSP48E1s (`npu_mac_pair_shared`).
- Element-wise engine for ADD, MEAN, the LayerNorm tail (with on-chip `OP_MEAN -> rowvec2` writeback avoiding DDR round-trips across all 17 LayerNorms, step 50) and the attention softmax, plus single-job streaming gathered embedding `ADD` (`FLAGS.ew_gather`, per-row pointers preloaded in `tab3` and non-overlapping `[PAD]` prefix/suffix loads, steps 49–50) and packed multi-table `S_VLOAD` (`vl_sel = 13, 14, 15`, loading six constant `LN1P` tables in one 1536-word burst and two `ADD` scale tables in one 512-word burst, shrinking the command list to 2,645 entries, steps 49–50). Unused element-wise opcodes (`SQD_EN = 0`, `SUB_EN = 0`, `ROWSUM_EN = 0`, `MUL_EN = 0`) are gated off in RTL since steps 49–50 (with CPU reference fallbacks and 4-lane `OP_ADD` identity copies for `npu_copy_begin` / `npu_ystore_flush`), freeing two `DSP48E1`s for `wsx2` and `cs_e5_prod` and removing the `e5_sub` / `e5_mul` paths.
- The NPU reads and writes DDR by itself with AXI bursts, merging contiguous full-width or single-row write-backs into burst streams (`y_contig`).
- A result can stay inside the NPU (X store including offset block `CFG_XW_BASE` for multi-head `P·V -> AttnOut+ResAdd`, Y store, or residual store) to feed the following layers and the full-width LayerNorms without DDR round-trips.
- LayerNorm in one pass (`FLAGS.ln1p`, step 44): the per-row table of the 256 possible squared-difference results depends only on the row's mean code, so the 256 tables of every LayerNorm are computed at `Prepare`. For each row the NPU loads that row's table from DDR (64 beats, requested two rows ahead), sums the row from the Y store while it keeps the words in a two-row delay buffer, turns the row sum into the reciprocal square root with a 7-step search over at most 127 thresholds (the second MEAN, the epsilon ADD and the RSQRT of the graph folded into one step function), and the 4-lane tail reads the row from the delay buffer. A full-width LayerNorm takes 19.8 k NPU cycles instead of 39.1 k. All 17 LayerNorms of an inference run this way. The two-pass path (`FLAGS.tbl`: the table built on-chip per row, on two lanes) is still there for a LayerNorm the one-pass job cannot take; since step 46 no LayerNorm of this model needs it.
- Only the degenerate softmax of this model (every `exp()` below the row maximum is 0, decided from the quantization parameters at `Prepare`) runs on the NPU (`OP_SMDEG`). The general two-pass softmax is switched off in the RTL since step 45 (`SM_EN = 0`); a softmax that is not degenerate takes the CPU path.
- Extra ports to the CPU D-cache keep memory coherent in hardware.
- Not in use: the 4-lane Canonical Huffman weight stream decoder of step 41 is switched off since step 43 (`WCOMP_EN = 0` in `npu_fc.v`, `NPU_WCOMP_ENABLE 0` in `npu_api.h`). It did not save cycles, because the MAC array takes four weights per cycle, the same as the AXI bus, and it cost 2.7 k LUTs.

**CPU** (`Platform/hw/srcs/sources_1/imports/`)

- 64 KB 2-way I-cache (with BRAM tag/valid arrays) and 32 KB 2-way D-cache.
- Pipeline and datapath changes that close timing at 125 MHz (`8.000 ns` period) with the unmodified template `build_SoC.tcl`:
  - An instruction that enters EX first takes its forwarded operands and ALU mux outputs into registers (`alu_a_q`, `alu_b_q`), while memory accesses and branches/jumps compute their address or comparison into registers first (`mem_addr_q`, `br_*_q`, steps 47–49). Because the NPU runs its own command list, the extra CPU EX cycle costs negligible inference time while freeing slack for 125 MHz.
  - D-cache: tag compare in front of the bypass select, valid / dirty / LRU bits written one cycle late with a bypass, word offset and refill way from registers, and read data way-selected one cycle after the valid strobe with registered writeback completion (`dcache_pro.v`, `MEM.v`, `way_32Bx512.v`, `lru_1b.v`, steps 47–48).
  - No branch prediction (the BTB is switched off, `BTB_EN = 0` in `Frontend_top.v`) and a register file in distributed RAM (`Register.v`), step 46: the CPU hardly takes part in an inference any more, so its cycles per instruction were traded for area and clock.
  - Replicated single-LUT6 `redirect_flush` cones and a dedicated branch/JALR target adder (`Backend_top.v`, `BranchUnit.v`, `PipelineCtrl.v`).
  - Pre-registered D-cache byte address (`d_cache_daddr_r`) and 1-cycle `CL_PREP` dirty-line clean stage (`dcache_pro.v`).
  - Instruction-register `clear` decoupled via `ID_pc_valid_out` gating in `Decode.v` (`ID_Reg.v`).
  - Replicated 2-bit forwarding select registers (`ForwardUnit.v`), single-adder subtract (`ALU.v`), 3-LUT6 radix-4 barrel shifter (`ALU_barrel_shifter.v`), and natively packed 2-cycle `DSP48E1` multiplier (`DSP_Multiplier.v`).
  - Compact 19-cycle radix-4 iterative divider (`Divider.v`).
- `Platform/hw/build_SoC.tcl` and the `.xdc` constraints are identical to the template files.

**Software** (`Platform/sw/project/`, `Platform/sw/tflm_patches/`)

- Kernels dispatch full layers and fused chains (10-node LayerNorm groups, FC + residual ADD, attention score-to-value chains, single-pass transposed `K` projections, and `NPU_VEC_COL` + `CFG_EW_RBASE` repeated-token batching on gathered Embedding `ADD`) to the NPU.
- The embedding sum of the rows that gather table row 0 (`[PAD]`) does not depend on the input: those rows are computed at `Prepare` and an inference whose token list ends in a run of them loads them into the NPU instead of computing them (step 44). Any other token list takes the path of step 41.
- The interpreter loop keeps, per node, its output tensor in a small array, so that a skipped node (dead, or done by an earlier node's NPU job) costs no read of the node itself; the graph plan keeps a tensor's state in one 16-byte record (step 44). (Until step 45 this loop was compiled into the host tools only, not into the firmware: a define the firmware build does not set. Step 46 fixes that.)
- Mathematically equivalent dynamic skipping and partial-row execution (`[CLS]` row 0 in the final encoder block, zero-copy `STRIDED_SLICE`, uniform-attention `V` column-sum shortcut, and DDR residency cache-walk bypass promises).
- Every output is bit-exact with the reference TFLM kernels for **any** input (verified across public cases and randomized hidden-like inputs).
- Hot functions are placed in distinct I-cache sets (`Platform/sw/runtime/hot_text.ld`, generated by `Platform/tools/hot_text.py`).

## Prepare / AllocateTensors Preprocessing

The TA asked that work done at `Prepare` be listed in the README. The following is done once, during `AllocateTensors()` / kernel `Prepare()`, outside the timed `Invoke()`. All of it depends **only** on the model graph, the constant weights and the quantization parameters, never on the input data:

1. **Quantization Parameters & Lookup Tables**:
   - Precomputes 256-entry INT8 lookup tables for `RSQRT`, `TANH`, scalar-constant `ADD`/`MUL` (with adjacent 256-word `t1`/`t2` scale tables packed contiguously in `fast_ops.h` for single-burst `NPU_VEC_TAB12` DMA), attention `MUL`/`ADD` chains, and `SOFTMAX` (`exp` tables and, for the degenerate softmax, the result for each possible number of tied row maxima).
   - Precomputes `MEAN` row-sum threshold/bucket tables and `FULLY_CONNECTED` per-channel bias + requantization multiplier/shift parameter vectors for DMA by the NPU.
2. **Static Graph Plan (`Platform/sw/project/graph_plan.cc`)**:
   - **Degenerate constant-scalar detection**: Evaluates scalar-constant INT8 `MUL` over all 256 possible int8 inputs (`-128..127`) using the reference kernel; if all 256 inputs quantize to the exact same constant (`MarkUniformOutput`), marks upstream nodes whose outputs have no other live consumers as dead (`IsDead`).
   - **Backward needed-prefix analysis**: From constant-index `STRIDED_SLICE` nodes (selecting row 0 `[CLS]` at the end of the final encoder layer), propagates the required byte prefix (`NeededPrefix`) backward across row-local operators so only needed rows are computed.
   - **Structural pattern recognition**: Identifies `FULLY_CONNECTED + residual ADD` pairs (`YStoreKeepCandidate`), `BATCH_MATMUL` split/merge `RESHAPE`/`TRANSPOSE` chains (`SplitRoleOf`, `MergeEndOf`, `SetTransposedBuffer`), 6-op attention chains (`RoleOf`), and 10-node LayerNorm groups (`LnGroupStart`). Whether a uniform attention lets the `V` projection be replaced by its column sums is decided at run time, in `fully_connected.cc` (`npu_fc_colsums_supported`).
3. **Pre-Assembled Fast-Node & LayerNorm Group Descriptors (`Platform/sw/project/fast_node.cc`, `PlanFinished`)**:
   - At the end of `AllocateTensors()`, assembles reusable NPU job descriptors and runtime guard conditions for all 17 LayerNorm 10-node groups (`GroupRun`) and lightweight LUT/scalar ops (`fastnode::Run`), avoiding first-`Invoke()` setup overhead while checking all runtime preconditions on every `Invoke()`.
4. **FFN Weights: Channel Order and Transpose (`Platform/sw/project/graph_plan.cc`, `Platform/sw/project/ffn_order.h`, `npu_outer_add` in `Platform/sw/project/npu_api.h`)**:
   - Channel order (steps 47 and 49): the 2048 intermediate channels of an FFN can be numbered in any order without changing any output, as long as both layers use the same permutation. For each of the 8 FFNs, copies of the up-projection's weights and bias (rows) and of the down-projection's weights (columns) are made in the order of the constant permutation table `ffn_order.h`. Since step 49 `ffn_order.h` is generated offline strictly from the model's constant weights/biases and 160 synthetic random-token inputs (**zero public test samples used**), clustering co-active channels via pairwise co-activation / Jaccard / weight-cosine similarity and simulated annealing over 32-channel 4 KB burst pages so the NPU merges longer bursts. It affects execution time only and produces bit-identical outputs for any permutation or arbitrary input. The model file is not changed.
   - Transpose: at the end of `AllocateTensors()` (`Finalize()`), for every FFN down-projection `FULLY_CONNECTED` whose input comes from the up-projection (weight zero point 0, input zero point known from the graph), copies its constant INT8 weights (in the channel order above) transposed into a 4 KB-aligned region of the `.noinit` weight pool, one block of 128 output channels after the other and 128 bytes per intermediate channel in each block, so that up to 8 neighbouring active channels (`256` beats, `1 KB`) never cross an unaligned 4 KB AXI page boundary. Which channels are active is decided at run time by the NPU from the actual activations; the transpose itself depends only on the constant weights.

5. **LayerNorm One-Pass Tables (`Platform/sw/project/fast_node.cc`, `BuildOnePass`, steps 44 and 49)**:
   - For each of the LayerNorm groups assembled in item 3, evaluates the group's own `SQUARED_DIFFERENCE` element function for all 256 x 256 (mean code, x) pairs into a 64 KB table (identical parameter sets share one table), folds the second `MEAN`'s thresholds, the epsilon `ADD`'s 256-entry table and the `RSQRT`'s 256-entry table into at most 127 (threshold, value) steps, and packs the six constant vectors/tables (`beta_scaled`, `sub_table2`, `add_table_a`, `add_table_d`, `seg`, `gamma` — `1,536` words) into one contiguous block (`packed_consts`) for single-burst `NPU_VEC_LN1P` loading. The tables are written back to DDR once; the NPU reads them at run time.

6. **Embedding Rows of Table Row 0 (`Platform/sw/project/fast_kernel.h`, `PlanGatheredAdd`, step 44)**:
   - When an `ADD` has one operand gathered from a constant table and the other operand constant, evaluates the node's own element function for table row 0 against every row of the constant operand (125 x 512 results and their row sums), and, for the LayerNorm that reads the result, the first `MEAN`'s value of each of those rows. At run time they are used only for a trailing run of index 0 in the token list, after checking table, operand, shape and parameters.

7. **NPU Command List (`Platform/sw/project/npu_seq.cc`, recorded from `Platform/sw/tflm_patches/tensorflow/lite/micro/micro_graph.cc`, step 46)**:
   - As the last step of `AllocateTensors()` the graph is run four times with **all-zero token ids**: once to build everything that is built on first use, then three times while the NPU instructions of nodes 17 to 356 are recorded, with the three run-time questions (see the design section) answered both ways. The recordings are merged into one list with conditional jumps and written to DDR. The list holds instructions only (pointers, shapes, quantization parameters), no result of those runs. The three recordings must agree on every instruction outside the alternatives, and any step in which the CPU itself touches tensor data makes the recording fail; in both cases there is no list and every node runs through its kernel.

8. **Small Tables for the Last Nodes (step 46)**: the int8 `TANH` table is also kept as the NPU's `ADD` table (`tanh.cc`), and the weights and bias of the two-output classifier are copied and filled up with zeros to four outputs (`fully_connected.cc`), because an NPU job has a multiple of four outputs.

Not active: the Canonical Huffman encoding of the FC weights at `Prepare` (step 41) is switched off since step 43 (`NPU_WCOMP_ENABLE 0`); no weight is encoded.

## Additional Comment

- The clock is **125 MHz** (`PLATFORM_CLOCK_HZ` in `Platform/sw/app/platform_config.h`, in 5 MHz steps). The design fills the device (98.3 % of the slices, 84.5 % of the LUTs, 99.6 % of the BRAM, every DSP); the slack is positive across all checks (WNS +0.045 ns, WHS +0.005 ns, WPWS +0.206 ns) with the unmodified template `build_SoC.tcl` and `.xdc`.
- The model is the template's `bert_medium_int8.tflite`, unchanged: no custom model, so there is no extra `.tflite` or `.h` to upload. `linker.ld` keeps the template's memory regions and gets `.sdata`, `.sbss`, a `.noinit (NOLOAD)` section (the 26 MB pool of reordered and transposed FFN weights filled at `Prepare`, aligned to 4 KB; it adds 0 bytes to `main.bin`), and an include of `hot_text.ld`, which only orders code inside `.text`.
- FULLY_CONNECTED and BATCH_MATMUL run on the NPU. The NPU calls are made from `Platform/sw/tflm_patches/tensorflow/lite/micro/kernels/fully_connected.cc` and `batch_matmul.cc` (descriptors at `Prepare`, NPU instructions at `Eval`), which the TA confirmed is fine; `kernels/internal/reference/batch_matmul.h` and `integer_ops/fully_connected.h` are patched as well.
- The time of a sample depends on its input since step 42 (the FFN down-projection skips the intermediate channels that are zero for every token, and a trailing run of `[PAD]` tokens is loaded instead of computed). Both are decided at run time from the actual data and the output is the same as the reference for any input.
- `Platform/sw/project.mk` is committed: model, profile, 8 MB arena, nothing else. A clean clone builds as is.
- The AXI interface, the number of AXI masters and slaves, the memory map, the `.xdc` files, `build_SoC.tcl` and the performance counters (`CSR.v`) are the template's. The block design only adds the D-cache coherence ports between the NPU and the CPU (the clock values stored in it are rewritten by `build_SoC.tcl` from `platform_config.h` at build time).
- The CPU RTL is changed (caches, pipeline timing, shifter, multiplier, divider).
- `tflite-micro/` is not changed. All changes are in `Platform/sw/tflm_patches/`: kernels, and the interpreter loop `micro_graph.cc`, which starts the command list and goes on after it.
- `Platform/sw/app/tflm_runner.cc`, `Platform/sw/project/proj_menu.cc` and the Makefiles are the template files; `make prog`, `make run` and the menu work as in the template. Of the other template sources, `Platform/sw/project/tflm_ops.cc` gets one call that sets up the NPU before the interpreter is built.

## More

- [HISTORY.md](HISTORY.md): every optimization step with its board result.
- [docs/PROFILING.md](docs/PROFILING.md): full profiling of the team version (step 24) and step 32, side by side, with the roofline and time-breakdown charts.
- [docs/DESIGN.md](docs/DESIGN.md): what steps 25 to 41 and steps 44 to 50 changed, and in which files.
- `Platform/sw/host/`: host tools (golden model, NPU co-simulation).
- `Platform/tools/`: SoC simulation, netlist replay, D-cache walker and divider testbenches, board traces (`profiles/`), `board_run.py` (program and run the test without a keyboard).
- `Platform/tools/op_trace.patch`: per-node trace on the board, for debugging only.
