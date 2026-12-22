#ifndef PLATFORM_SW_PROJECT_NPU_SEQ_H_
#define PLATFORM_SW_PROJECT_NPU_SEQ_H_

// The encoder as one NPU command list (rev 22).
//
// Between the LayerNorm of the embeddings and the first LayerNorm of the last
// block that only handles row 0, the CPU does nothing but configure and start
// NPU jobs, and the instructions it sends do not depend on the input: every
// pointer, shape and quantization parameter comes from the model. Only three
// questions are answered from the data, all three by the NPU itself:
//   - are so many FFN channels active that the dense order is better,
//   - did they overflow the X store,
//   - is a head's attention uniform for every query (each row of scores one
//     value repeated).
// So the instructions are recorded once, at the end of AllocateTensors(), by
// running the graph with all-zero token ids and each question answered both
// ways, and put together as a list with conditional jumps (NPU.v, LIST). An
// Invoke then hands the NPU the list; the interpreter goes on after it.
//
// The recording holds no result of that run, only instructions. The three
// passes must agree on every instruction outside the alternatives; when they
// do not, or anything else is not as expected, there is no list and every
// node runs through its kernel as before.

#include <stdint.h>

#include "npu_api.h"

namespace npuseq {

// ---- interpreter (micro_graph.cc) -------------------------------------------
// The plan starts over (graph_plan.cc, Reset).
void Reset();
// Nodes [first, last] are what the list replaces.
void SetRange(int first, int last);
int First();   // -1 = none
int Last();
// Not recorded yet.
bool WantRecord();
// Pass 0..kPasses-1 of the recording.
const int kPasses = 3;
void BeginPass(int pass);
void EndPass();
// Puts the list together. False: no list.
bool Assemble();

// Before node First(). True: the nodes up to Last() are done.
bool Enter();
// Before node Last() + 1, when Enter() returned false.
void Leave();

// Tests: number of times the list ran; entries in it.
#if defined(HOST_COSIM) && HOST_COSIM
extern bool test_off;   // run every node through its kernel all the same
#endif
uint32_t Runs();
int Entries();

}  // namespace npuseq

#endif  // PLATFORM_SW_PROJECT_NPU_SEQ_H_
