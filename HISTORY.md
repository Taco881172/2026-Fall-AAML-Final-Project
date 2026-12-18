# Optimization History

Every step was measured on the board.

- **Cycles**: one sample, sum of all nodes (or full `Invoke()` on steps 33–41), measured on the board.
- **Time**: cycles / clock.
- Traces are in `Platform/tools/profiles/` (`<step>_<name>.trace`).

| Step | Commit    | Change                                                                  | Clock   | Cycles   | Time      |
|-----:|-----------|-------------------------------------------------------------------------|--------:|---------:|----------:|
| 0    | `278b30c` | Template software                                                       | 65 MHz  | 52.63 G  | 809.7 s   |
| 1    | `1f11cc4` | NPU dot product for FC and BATCH_MATMUL                                 | 65 MHz  | 5.02 G   | 77.3 s    |
| 2    | `15feaf9` | Software optimization                                                   | 65 MHz  | 1.79 G   | 27.5 s    |
| 3    | `6d83d64` | Matrix engine for FC                                                    | 65 MHz  | 841.6 M  | 12.9 s    |
| 4    | `c051473` | Element-wise ops on the NPU (LayerNorm, residual)                       | 65 MHz  | 234.0 M  | 3.60 s    |
| 5    | `f25e1c5` | BATCH_MATMUL on the matrix engine                                       | 65 MHz  | 180.3 M  | 2.77 s    |
| 6    | `852c652` | Cache coherence in hardware                                             | 65 MHz  | 176.5 M  | 2.72 s    |
| 7    | `39f53f5` | Attention chain on the NPU                                              | 65 MHz  | 127.5 M  | 1.96 s    |
| 8    | `f2a9539` | Outputs written in their final layout, two weights per cycle            | 65 MHz  | 36.66 M  | 564.1 ms  |
| 9    | `40d1b59` | LayerNorm tail in one NPU pass                                          | 70 MHz  | 29.27 M  | 418.2 ms  |
| 10   | `decd403` | Tables for MEAN, SOFTMAX and TANH                                       | 70 MHz  | 25.21 M  | 360.2 ms  |
| 11   | `ad1dff1` | Four weights per cycle, tables loaded from DDR                          | 60 MHz  | 17.87 M  | 297.8 ms  |
| 12   | `9e82ff6` | Plan at Prepare, software caches, dead mask ops skipped                 | 60 MHz  | 16.68 M  | 278.0 ms  |
| 13   | `6ec7441` | GATHER read in place by the NPU, bucket index for MEAN                  | 60 MHz  | 15.99 M  | 266.6 ms  |
| 14   | `215dbc4` | Smaller MEAN bucket index                                               | 60 MHz  | 15.78 M  | 263.0 ms  |
| 15   | `593d11a` | FC result stays in the NPU for the residual ADD                         | 60 MHz  | 15.38 M  | 256.3 ms  |
| 16   | `0de138f` | FFN intermediate stays in the NPU                                       | 60 MHz  | 14.41 M  | 240.2 ms  |
| 17   | `76d07be` | Small nodes replay results recorded at Prepare                          | 60 MHz  | 13.79 M  | 229.9 ms  |
| 18   | `4ad4699` | One-pass softmax, write-back during compute, residual ADD inside FC, MEAN on the NPU | 60 MHz | 12.21 M | 203.4 ms |
| 19   | `f51ca8d` | Faster D-cache walker                                                   | 60 MHz  | 11.91 M  | 198.4 ms  |
| 20   | `d7bad4e` | CPU: 32 KB I-cache, shorter critical paths                              | 70 MHz  | 11.81 M  | 168.7 ms  |
| 21   | `b4a3177` | LayerNorm output also stays in the NPU, lower fixed costs               | 70 MHz  | 11.16 M  | 159.4 ms  |
| 22   | `6448383` | Attention-out FC and its residual ADD in one pass                       | 70 MHz  | 10.99 M  | 157.1 ms  |
| 23   | `a3b1577` | CPU timing fixes, MEAN two rows at a time                               | 75 MHz  | 10.99 M  | 146.6 ms  |
| 24   | `b62e5a1` | CPU timing fixes                                                        | 80 MHz  | 11.07 M  | 138.3 ms  |
| 25   | `381333a` | CPU timing fixes                                                        | 85 MHz  | 11.25 M  | sim       |
| 26   | `a2686bb` | 64 KB I-cache                                                           | 85 MHz  | 10.91 M  | sim       |
| 27   | `af3f282` | NPU: LayerNorm variance at two elements per cycle                       | 85 MHz  | 10.44 M  | sim       |
| 28   | `d7933e7` | Steps 25 to 27 together, Vivado strategy for `impl_1`                   | 85 MHz  | 10.37 M  | 122.0 ms  |
| 29   | `661d976` | NPU: LayerNorm tail at two elements per cycle                           | 85 MHz  | 9.73 M   | sim       |
| 30   | `9a019ad` | CPU: forwarding select registered one cycle early                       | 85 MHz  | 9.88 M   | 116.2 ms  |
| 31   | `4c08ac4` | Hot functions placed in distinct I-cache sets                           | 85 MHz  | 9.76 M   | 114.8 ms  |
| 32   | `6fecb93` | LayerNorm tail ADD and MEAN replayed from a recording                   | 85 MHz  | 9.67 M   | 113.8 ms  |
| 33   | `8b353f0` | Template `build_SoC.tcl` again; D-cache index in registers, iterative divider | 85 MHz | 9.66 M | 113.6 ms |
| 34   | `70e8883` | D-cache index registers do not wait for the tag compare                 | 90 MHz  | 9.69 M   | 107.7 ms  |
| 35   | `02bb697` | NPU: residual store, LayerNorm variance from the Y store; timing fixes  | 95 MHz  | 9.27 M   | 97.6 ms   |
| 36   | `5246383` | NPU: variance table during write-back; LayerNorm group planned at Prepare | 95 MHz | 8.94 M  | 94.2 ms   |
| 37   | `52c3050` | All 17 LayerNorms fused, partial-row NPU ops, zero-copy slice, dead-node skip | 95 MHz | 8.85 M | 93.2 ms |
| 38   | `472623e` | 100 MHz CPU timing, NPU contiguous write-back (`y_contig`), DDR promises | 100 MHz | 8.69 M  | 86.9 ms   |
| 39   | `e876996` | 105 MHz CPU timing: radix-4 shifter, native DSP48E1 mul, early D-cache addr | 105 MHz | 8.70 M | 82.9 ms |
| 40   | `2785164` | NPU rev 16: 2-tok/cyc FC drain, on-chip LN/Emb/P·V->X/CSREQ loops      | 105 MHz | 8.04 M  | 76.6 ms   |
| 41   | `99d6797` | NPU rev 17: 4-lane Huffman weight stream decoder (`.noinit`) + Emb `[PAD]` batching | 105 MHz | 8.03 M | 76.5 ms |
| 42   | `4502274` | NPU rev 18: FFN2 dynamic zero skipping (outer product), 4-lane LayerNorm tail | 95 MHz | 6.70 M | 70.5 ms |
| 43   | `b6ff372` | Huffman decoder off (-3 k LUT), routing fixes: 100 MHz                  | 100 MHz | 6.68 M  | 66.8 ms   |
| 44   | `8742f7f` | NPU rev 20: LayerNorm in one pass, `[PAD]` rows kept since Prepare, CPU bookkeeping | 100 MHz | 6.30 M  | 63.0 ms   |
| 45   | `HEAD`    | NPU rev 21: timing fixes for five path groups, general softmax off: 105 MHz; hot code placed again | 105 MHz | 6.24 M  | 59.4 ms   |

## Final

The submitted build has no tracer: **6.24 M cycles mean, 54–62 ms** per public sample at 105 MHz (**296 ms** / `31,183,254` cycles for the 5 samples). The time now depends on the input: the FFN down-projection skips the intermediate channels that are zero for every token.

## Notes

- Step 11: the clock goes down to 60 MHz. The larger NPU makes the CPU timing worse.
- Step 20: CPU changes bring the clock back up.
- Steps 23 and 24: the cycle count does not go down. The gain is the clock.
- Steps 25 to 32: board rows are `make run` without the tracer (mean of the 5 samples). Rows marked sim were measured only in the SoC simulation.
- Step 29 alone fails timing (WNS -0.127 ns). Step 30 fixes it and uses the `Performance_NetDelay_high` strategy.
- Steps 28 to 32 were built with an implementation strategy set in `build_SoC.tcl`. That file may not be changed, so step 33 puts the template file back. With it the step 32 design fails timing at 85 MHz (WNS -0.231 ns) and at 80 MHz (-0.208 ns), on the D-cache: address select, index mux, tag read, compare, write enables, all in one cycle. Step 33 keeps the index in registers, loaded one cycle ahead, and frees 4 k LUTs (divider): WNS +0.155 ns at 85 MHz.
- Step 34: 90 MHz, WNS +0.088 ns. A D-cache miss costs two cycles more.
- Steps 33 to 42: board, mean of the 5 samples, no tracer. Every node output on the board equals the host reference (`Platform/tools/profiles/25_90mhz.trace` through `35_100mhz_no_huffman.trace`).
- Step 35: 14 residual loads and 14 write-backs less per inference (-0.40 M cycles in the SoC simulation). 95 MHz: WNS +0.041 ns.
- Step 36: NPU rev 13 builds a 256-entry squared-difference table per row and sums variance during Y-store write-back (`FLAGS.tbl`), and `PlanFinished` assembles 10-node LayerNorm groups at `Prepare` (`470 ms` / 5 samples on board, `27_95mhz_rev13.trace`).
- Step 37: Extends `LnGroup` to all 17/17 LayerNorms (including non-Y-store embedding and post-residual LayerNorms), routes partial-row (`[CLS]`) FC/LN and uniform-attention `V` column-sum directly through the NPU, aliases `STRIDED_SLICE`, and fast-skips dead/absorbed nodes in `InvokeSubgraph` (`465 ms` / 5 samples on board, `28_95mhz_step4.trace`).
- Step 38: Moves I-cache tag/valid arrays to BRAM (`icache_plus.v`), adds NPU `y_contig` write-back burst merging (-159 k cycles/sample), adds `SetInDdrPrefix` / `npu_promise_in_ddr` cache-walk bypass promises, and closes 100 MHz at WNS +0.136 ns (`434 ms` / 5 samples on board, `29_100mhz_ycontig.trace`, `30_100mhz_step4b.trace`).
- Step 39: Closes 105 MHz at WNS +0.054 ns, WHS +0.012 ns, WPWS +0.206 ns (`414 ms` / 5 samples on board, `83 ms` on sample 0 and `82 ms` on samples 1–4, `31_105mhz_final.trace`).
- Step 40: NPU rev 16 eliminates DDR write-backs across all 16 full-width LayerNorms, drains 2 tokens/cycle on non-flat `OP_FC` (`u_rq5` + parity-swizzled `ymem` + dual-bank `rowmax`/`rowcnt`), writes multi-head `P·V` directly to `X store` (`CFG_XW_BASE = 128`) for `AttnOut + ResAdd`, accumulates gathered embeddings on-chip (`CFG_EW_RBASE`) into `Emb-LN`, and requantizes uniform-attention `BMM` column sums on-chip (`OP_CSREQ`). Closes 105 MHz at WNS +0.140 ns, WHS +0.007 ns, WPWS +0.206 ns (`382 ms` / 5 samples on board, `77 ms` on sample 0 and `76 ms` on samples 1–4, `32_105mhz_rev16.trace`).
- Step 41: NPU rev 17 adds a lossless 4-lane parallel Canonical Huffman FC weight stream decoder (`FLAGS.wcomp`, `VEC 10`) fed from a runtime-encoded `.noinit (NOLOAD)` DDR3 weight pool (0 extra bytes in `main.bin`, cutting DDR3 reads by 2.60 M AXI beats / 10.39 MB per inference), merges transposed `K` projections into a single `OUTC=512` `FLAGS.flat` pass, preloads `other` via `OP_YLOAD` and batches adjacent equal-token (`[PAD]`) rows via `NPU_VEC_COL` + `CFG_EW_RBASE` in gathered Embedding `ADD` (-35.6 k cycles/sample), and regenerates `hot_text.ld`. Closes 105 MHz at WNS +0.002 ns, WHS +0.006 ns, WPWS +0.206 ns (`382 ms` / `40,156,195` cycles for 5 samples on board, `76 ms` on all 5 samples `0..4`, `33_105mhz_rev17_wcomp.trace`).
- Step 42: NPU rev 18. While the FFN up-projection writes its output, the NPU records the intermediate channels that are non-zero for at least one token; the down-projection then reads only those weight rows (transposed at `Prepare`) and accumulates outer products, two tokens per cycle in the drain (`S_OUTER`, `FLAGS.outer`). The LayerNorm tail runs four elements per cycle on DSP48E1s borrowed from 10 MAC pairs. Co-simulation: NPU node cycles for the 5 samples 36.18 M -> 28.54 M, AXI reads 26.33 M -> 20.80 M beats. The design uses 58.1 k LUT and every slice; 105 MHz fails (WNS -1.505 ns, almost all on paths with 0 to 2 logic levels, i.e. routing), so the clock goes down to 95 MHz (WNS +0.175 ns). Board: 352 ms / `33,509,712` cycles for 5 samples (samples 0 to 4: 69, 65, 70, 72 and 74 ms), `34_95mhz_rev18_sparse.trace`.
- Step 43: the Huffman weight decoder of step 41 is switched off (`WCOMP_EN = 0`, `NPU_WCOMP_ENABLE 0`): with it off, the co-simulated NPU node cycles of the 5 samples are the same (28.536 M against 28.538 M), and the design is 2.7 k LUTs smaller. Routing fixes from the path groups of the failed 105 MHz builds: `max_fanout` on the broadcast registers (`p6_cap`, `om1_v`, `om1_vmask`, `ser_t`, `op_mode`, `vw_idx`, `q8_oc`, `flags`), `q8_oc == 0` / `q8_oc == oc_last` computed one stage early, a pipelined copy of `l4_mask`, and the CPU's NPU configuration write registered once inside `npu_fc` (the CPU waits for the registered `NPU_done`, so the next NPU instruction arrives at least two cycles later). 105 MHz: WNS -0.219 ns (48 endpoints); 100 MHz: WNS +0.112 ns. Board: 333 ms / `33,382,005` cycles for 5 samples (samples 0 to 4: 65, 62, 67, 68 and 70 ms), `35_100mhz_no_huffman.trace`.
- Step 44 (NPU rev 20): LayerNorm in one pass (`FLAGS.ln1p`): the 256 squared-difference tables of each LayerNorm come from `Prepare`, the NPU loads the row's table, sums the row from the Y store into a two-row delay buffer, searches the reciprocal square root in at most 127 thresholds and runs the tail on the delayed row; a LayerNorm group goes from 39.1 k to 19.8 k NPU cycles (15 of the 17 groups per inference; the two single-row ones keep the old path). The embedding rows of `[PAD]` are computed at `Prepare` and loaded instead of computed when the token list ends in a run of them (sample 1: 81.2 k -> 18.3 k NPU cycles for the embedding `ADD`). Co-simulation: NPU node cycles for the 5 samples 28.54 M -> 26.88 M. On the CPU side (0.72 M of the 5.70 M cycles of a sample in the SoC simulation's profile, flat and bound by cache misses): the graph plan keeps a tensor's state in one 16-byte record, the interpreter loop keeps every node's output tensor in a small array for the skip test, the dead-node test at the top of a kernel is not repeated inside that loop, and the pool of transposed FFN down-projection weights is aligned to 4 KB (one 512-byte row in eight used to cross a 4 KB boundary, which costs a second read burst; where the pool landed depended on the size of everything linked before it). +367 LUT after synthesis; 100 MHz, WNS +0.112 ns, WHS +0.008 ns. Board: 5 / 5 PASS, `31,499,578` cycles = 314 ms for the 5 samples (58–66 ms per sample); every written node output equals the host reference (`Platform/tools/profiles/36_100mhz_ln_one_pass.trace`). Netlist replay with the new self-test (`--selftest-ln1p`): all match.
- Step 45 (NPU rev 21): 105 MHz closes at WNS +0.024 ns, WHS +0.010 ns, WPWS +0.206 ns after seven builds of the step 44 logic (WNS -0.235, -0.265, -0.248, -0.447, -0.063, -0.074, +0.024 ns). Each failing build failed on a different group of paths (the device is full), and each group was fixed: the table-load strobe of the one-pass LayerNorm taken from registers instead of the serializer's ready chain, the row-capture strobe sent through two levels of registers (`p4_cap`, `p5_cap`), the x-register enable of the MAC lanes driven by one register (`x_en_m`; in the outer-product mode x is latched one cycle later, the X store output is still the same word), the one-pass flag registered, and the general two-pass softmax removed (`SM_EN = 0`; every softmax of the model is the degenerate kind, any other one takes the CPU path). Every change has an `ifndef SYNTHESIS` assertion against the signal it replaces. 55.0 k LUT. A clean clone rebuilds to the same WNS. Board with the step 44 software: `31,573,808` cycles = 300 ms for the 5 samples (a sample takes about 15 k cycles more than at 100 MHz, the DDR latency is fixed in time). `sw/runtime/hot_text.ld` generated again, this time from a profile of the firmware as submitted: the SoC simulation's PC profile does not need the tracer when it is given the addresses of `MicroInterpreter::Invoke` (twice) and `perf_print_cycles` as `SOC_PROF_SYMS`. The placement in use came from a profile of the traced firmware and left 175 of the 1,728 executed code lines beyond the two ways of their I-cache set; the new one leaves 38. Board: 5 / 5 PASS, `31,183,254` cycles = 296 ms for the 5 samples (54–62 ms per sample); every written node output equals the host reference (`Platform/tools/profiles/37_105mhz_timing.trace`). Netlist replay: all match.
- Total: about 810 s to 59.4 ms, about 13,600 times faster.
