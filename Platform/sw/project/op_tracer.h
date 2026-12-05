#ifndef PLATFORM_SW_PROJECT_OP_TRACER_H_
#define PLATFORM_SW_PROJECT_OP_TRACER_H_

// Debug-only per-node tracer. Plugs into TFLM through MicroProfilerInterface,
// so nothing under tflite-micro is modified.
//   - cycles spent in every node (358 of them for BERT-Medium)
//   - optional FNV-1a checksum of every node's first output tensor, so a
//     board run and a host run can be diffed node by node
//   - optional hook (used on the host to dump tensors to files)

#include <stddef.h>
#include <stdint.h>

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_profiler_interface.h"
#include "tensorflow/lite/schema/schema_generated.h"

class OpTracer : public tflite::MicroProfilerInterface {
 public:
  static const int kMaxNodes = 512;

  typedef void (*NodeHook)(void* user, int node, const char* op,
                           const TfLiteEvalTensor* out, size_t bytes);

  // Call after AllocateTensors().
  void Attach(const tflite::Model* model,
              const tflite::MicroInterpreter* interpreter);
  void set_checksum(bool on) { checksum_ = on; }
  void set_hook(NodeHook hook, void* user) {
    hook_ = hook;
    hook_user_ = user;
  }

  // Call right before every interpreter.Invoke().
  void BeginInvoke();
  // Per-op-type summary; per_node additionally prints one "@N" line per node.
  void Report(const char* label, bool per_node) const;

  uint32_t BeginEvent(const char* tag) override;
  void EndEvent(uint32_t event_handle) override;

 private:
  const tflite::SubGraph* subgraph_ = nullptr;
  const TfLiteContext* context_ = nullptr;
  bool checksum_ = false;
  NodeHook hook_ = nullptr;
  void* hook_user_ = nullptr;

  int next_node_ = 0;
  uint64_t start_ = 0;
  const char* tag_[kMaxNodes];
  uint64_t cycles_[kMaxNodes];
  uint32_t sum_[kMaxNodes];
  uint32_t bytes_[kMaxNodes];
  uint8_t dead_[kMaxNodes];
};

#endif  // PLATFORM_SW_PROJECT_OP_TRACER_H_
