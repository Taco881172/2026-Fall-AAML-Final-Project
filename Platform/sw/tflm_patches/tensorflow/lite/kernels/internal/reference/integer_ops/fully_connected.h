/* Copyright 2019 The TensorFlow Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/
#ifndef TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_INTEGER_OPS_FULLY_CONNECTED_H_
#define TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_INTEGER_OPS_FULLY_CONNECTED_H_

#include <algorithm>

#include "npu_api.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/portable_tensor_utils.h"

namespace tflite {
namespace reference_integer_ops {

// For per-channel functions, since it is defined in quantization spec that
// weights are symmetric
// (https://www.tensorflow.org/lite/performance/quantization_spec#symmetric_vs_asymmetric),
// zero_point (params.weights_offset) is always 0.
// However, for per-tensor functions, params.weights_offset is still applied for
// backward compatibility.

inline void FullyConnectedPerChannel(
    const FullyConnectedParams& params, const int32_t* output_multiplier,
    const int* output_shift, const RuntimeShape& input_shape,
    const int8_t* input_data, const RuntimeShape& filter_shape,
    const int8_t* filter_data, const RuntimeShape& bias_shape,
    const int32_t* bias_data, const RuntimeShape& output_shape,
    int8_t* output_data) {
  const int32_t input_offset = params.input_offset;
  const int32_t output_offset = params.output_offset;
  const int32_t output_activation_min = params.quantized_activation_min;
  const int32_t output_activation_max = params.quantized_activation_max;
  TFLITE_DCHECK_GE(filter_shape.DimensionsCount(), 2);
  TFLITE_DCHECK_EQ(output_shape.DimensionsCount(), 2);

  TFLITE_DCHECK_LE(output_activation_min, output_activation_max);
  const int filter_dim_count = filter_shape.DimensionsCount();
  const int batches = output_shape.Dims(0);
  const int output_depth = output_shape.Dims(1);
  TFLITE_DCHECK_LE(output_depth, filter_shape.Dims(filter_dim_count - 2));
  const int accum_depth = filter_shape.Dims(filter_dim_count - 1);
  for (int b = 0; b < batches; ++b) {
    for (int out_c = 0; out_c < output_depth; ++out_c) {
      int32_t acc = 0;
      for (int d = 0; d < accum_depth; ++d) {
        int32_t input_val = input_data[b * accum_depth + d];
        int32_t filter_val = filter_data[out_c * accum_depth + d];
        acc += filter_val * (input_val + input_offset);
      }
      if (bias_data) {
        acc += bias_data[out_c];
      }
      acc = MultiplyByQuantizedMultiplier(acc, output_multiplier[out_c],
                                          output_shift[out_c]);
      acc += output_offset;
      acc = std::max(acc, output_activation_min);
      acc = std::min(acc, output_activation_max);
      output_data[out_c + output_depth * b] = static_cast<int8_t>(acc);
    }
  }
}

template <typename AccumScalar>
inline void FullyConnectedPerChannel(
    const FullyConnectedParams& params, const int32_t* output_multiplier,
    const int* output_shift, const RuntimeShape& input_shape,
    const int16_t* input_data, const RuntimeShape& filter_shape,
    const int8_t* filter_data, const RuntimeShape& bias_shape,
    const AccumScalar* bias_data, const RuntimeShape& output_shape,
    int16_t* output_data) {
  const int32_t output_activation_min = params.quantized_activation_min;
  const int32_t output_activation_max = params.quantized_activation_max;
  TFLITE_DCHECK_GE(filter_shape.DimensionsCount(), 2);
  TFLITE_DCHECK_GE(output_shape.DimensionsCount(), 1);

  TFLITE_DCHECK_LE(output_activation_min, output_activation_max);
  const int filter_dim_count = filter_shape.DimensionsCount();
  const int output_dim_count = output_shape.DimensionsCount();
  const int batches = FlatSizeSkipDim(output_shape, output_dim_count - 1);
  const int output_depth = output_shape.Dims(output_dim_count - 1);
  TFLITE_DCHECK_LE(output_depth, filter_shape.Dims(filter_dim_count - 2));
  const int accum_depth = filter_shape.Dims(filter_dim_count - 1);
  for (int b = 0; b < batches; ++b) {
    for (int out_c = 0; out_c < output_depth; ++out_c) {
      AccumScalar acc = 0;
      for (int d = 0; d < accum_depth; ++d) {
        int32_t input_val = input_data[b * accum_depth + d];
        int32_t filter_val = filter_data[out_c * accum_depth + d];
        acc += filter_val * input_val;
      }
      if (bias_data) {
        acc += bias_data[out_c];
      }
      int32_t acc_scaled = MultiplyByQuantizedMultiplier(
          acc, output_multiplier[out_c], output_shift[out_c]);
      acc_scaled = std::max(acc_scaled, output_activation_min);
      acc_scaled = std::min(acc_scaled, output_activation_max);
      output_data[out_c + output_depth * b] = static_cast<int16_t>(acc_scaled);
    }
  }
}

inline void FullyConnected(
    const FullyConnectedParams& params, const RuntimeShape& input_shape,
    const int8_t* input_data, const RuntimeShape& filter_shape,
    const int8_t* filter_data, const RuntimeShape& bias_shape,
    const int32_t* bias_data, const RuntimeShape& output_shape,
    int8_t* output_data) {
  const int32_t input_offset = params.input_offset;
  const int32_t filter_offset = params.weights_offset;
  const int32_t output_offset = params.output_offset;
  const int32_t output_multiplier = params.output_multiplier;
  const int output_shift = params.output_shift;
  const int32_t output_activation_min = params.quantized_activation_min;
  const int32_t output_activation_max = params.quantized_activation_max;
  TFLITE_DCHECK_GE(filter_shape.DimensionsCount(), 2);
  TFLITE_DCHECK_GE(output_shape.DimensionsCount(), 1);

  TFLITE_DCHECK_LE(output_activation_min, output_activation_max);
  const int filter_dim_count = filter_shape.DimensionsCount();
  const int output_dim_count = output_shape.DimensionsCount();
  const int batches = FlatSizeSkipDim(output_shape, output_dim_count - 1);
  const int output_depth = output_shape.Dims(output_dim_count - 1);
  TFLITE_DCHECK_LE(output_depth, filter_shape.Dims(filter_dim_count - 2));
  const int accum_depth = filter_shape.Dims(filter_dim_count - 1);

#if NPU_ENABLE
  // Matrix engine: the whole layer in hardware (weights streamed once, all
  // batch rows in parallel, requantisation included).
  if (filter_offset == 0) {
    NpuFcJob job;
    job.input = input_data;
    job.filter = filter_data;
    job.bias = bias_data;
    job.output = output_data;
    job.rows = batches;
    job.accum_depth = accum_depth;
    job.out_depth = output_depth;
    job.input_offset = input_offset;
    job.output_multiplier = output_multiplier;
    job.output_shift = output_shift;
    job.output_offset = output_offset;
    job.activation_min = output_activation_min;
    job.activation_max = output_activation_max;
    if (npu_fc_supported(job)) {
      npu_fc_run(job);
      return;
    }
  }

  npu_seq_cpu_data();
#if !NPU_HAS_DOT
  // Small trailing layers (e.g. [1, 512] x [2, 512] classifier head) miss the
  // 4-channel matrix engine minimum: unpack four input bytes per 32-bit load
  // and accumulate two output channels per pass without an NPU cache walk.
  if (filter_offset == 0 && (accum_depth & 3) == 0 &&
      ((reinterpret_cast<uintptr_t>(input_data) |
        reinterpret_cast<uintptr_t>(filter_data)) &
       3u) == 0) {
    typedef uint32_t __attribute__((may_alias)) Word;
    const int words = accum_depth >> 2;
    for (int b = 0; b < batches; ++b) {
      const Word* wx =
          reinterpret_cast<const Word*>(input_data + b * accum_depth);
      int out_c = 0;
      for (; out_c + 2 <= output_depth; out_c += 2) {
        const Word* wf0 = reinterpret_cast<const Word*>(
            filter_data + out_c * accum_depth);
        const Word* wf1 = reinterpret_cast<const Word*>(
            filter_data + (out_c + 1) * accum_depth);
        int32_t acc0 = bias_data ? bias_data[out_c] : 0;
        int32_t acc1 = bias_data ? bias_data[out_c + 1] : 0;
        for (int k = 0; k < words; ++k) {
          const uint32_t xw = wx[k];
          const uint32_t w0 = wf0[k];
          const uint32_t w1 = wf1[k];
          const int32_t x0 = static_cast<int8_t>(xw) + input_offset;
          const int32_t x1 = static_cast<int8_t>(xw >> 8) + input_offset;
          const int32_t x2 = static_cast<int8_t>(xw >> 16) + input_offset;
          const int32_t x3 = static_cast<int8_t>(xw >> 24) + input_offset;
          acc0 += static_cast<int8_t>(w0) * x0 +
                  static_cast<int8_t>(w0 >> 8) * x1 +
                  static_cast<int8_t>(w0 >> 16) * x2 +
                  static_cast<int8_t>(w0 >> 24) * x3;
          acc1 += static_cast<int8_t>(w1) * x0 +
                  static_cast<int8_t>(w1 >> 8) * x1 +
                  static_cast<int8_t>(w1 >> 16) * x2 +
                  static_cast<int8_t>(w1 >> 24) * x3;
        }
        acc0 = MultiplyByQuantizedMultiplier(acc0, output_multiplier,
                                             output_shift) +
               output_offset;
        acc1 = MultiplyByQuantizedMultiplier(acc1, output_multiplier,
                                             output_shift) +
               output_offset;
        acc0 = std::max(output_activation_min,
                        std::min(output_activation_max, acc0));
        acc1 = std::max(output_activation_min,
                        std::min(output_activation_max, acc1));
        output_data[out_c + output_depth * b] = static_cast<int8_t>(acc0);
        output_data[out_c + 1 + output_depth * b] = static_cast<int8_t>(acc1);
      }
      for (; out_c < output_depth; ++out_c) {
        const Word* wf =
            reinterpret_cast<const Word*>(filter_data + out_c * accum_depth);
        int32_t acc = bias_data ? bias_data[out_c] : 0;
        for (int k = 0; k < words; ++k) {
          const uint32_t xw = wx[k];
          const uint32_t w = wf[k];
          acc += static_cast<int8_t>(w) *
                     (static_cast<int8_t>(xw) + input_offset) +
                 static_cast<int8_t>(w >> 8) *
                     (static_cast<int8_t>(xw >> 8) + input_offset) +
                 static_cast<int8_t>(w >> 16) *
                     (static_cast<int8_t>(xw >> 16) + input_offset) +
                 static_cast<int8_t>(w >> 24) *
                     (static_cast<int8_t>(xw >> 24) + input_offset);
        }
        acc = MultiplyByQuantizedMultiplier(acc, output_multiplier,
                                            output_shift) +
              output_offset;
        acc = std::max(output_activation_min,
                       std::min(output_activation_max, acc));
        output_data[out_c + output_depth * b] = static_cast<int8_t>(acc);
      }
    }
    return;
  }
#else
  // Dot-product engine: one burst dot product per output element. The input
  // row is the buffered operand (read once per batch row, reused for every
  // out_c); the weight row is streamed from DDR. Anything the NPU cannot
  // express falls through to the reference loop below.
  if (filter_offset == 0 && accum_depth >= 1 && accum_depth <= NPU_MAX_N &&
      npu_offset_ok(input_offset)) {
    npu_clean_range(input_data, static_cast<size_t>(batches) * accum_depth);
    for (int b = 0; b < batches; ++b) {
      const int8_t* input_row = input_data + b * accum_depth;
      for (int out_c = 0; out_c < output_depth; ++out_c) {
        int32_t acc = npu_dot(input_row, filter_data + out_c * accum_depth,
                              input_offset, accum_depth, out_c != 0);
        if (bias_data) {
          acc += bias_data[out_c];
        }
        acc =
            MultiplyByQuantizedMultiplier(acc, output_multiplier, output_shift);
        acc += output_offset;
        acc = std::max(acc, output_activation_min);
        acc = std::min(acc, output_activation_max);
        output_data[out_c + output_depth * b] = static_cast<int8_t>(acc);
      }
    }
    return;
  }
#endif  // !NPU_HAS_DOT
#endif  // NPU_ENABLE

  for (int b = 0; b < batches; ++b) {
    for (int out_c = 0; out_c < output_depth; ++out_c) {
      int32_t acc = 0;
      for (int d = 0; d < accum_depth; ++d) {
        int32_t input_val = input_data[b * accum_depth + d];
        int32_t filter_val = filter_data[out_c * accum_depth + d];
        acc += (filter_val + filter_offset) * (input_val + input_offset);
      }
      if (bias_data) {
        acc += bias_data[out_c];
      }
      acc = MultiplyByQuantizedMultiplier(acc, output_multiplier, output_shift);
      acc += output_offset;
      acc = std::max(acc, output_activation_min);
      acc = std::min(acc, output_activation_max);
      output_data[out_c + output_depth * b] = static_cast<int8_t>(acc);
    }
  }
}

inline void FullyConnectedWithPackedInt4Weights(
    const FullyConnectedParams& params, const RuntimeShape& input_shape,
    const int8_t* input_data, const RuntimeShape& filter_shape,
    const int8_t* filter_data, int8_t* unpacked_filter_data,
    const RuntimeShape& bias_shape, const int32_t* bias_data,
    const RuntimeShape& output_shape, int8_t* output_data) {
  TFLITE_DCHECK_NE(unpacked_filter_data, nullptr);
  tflite::tensor_utils::UnpackDenseInt4IntoInt8(
      filter_data, filter_shape.FlatSize(), unpacked_filter_data);
  FullyConnected(params, input_shape, input_data, filter_shape,
                 unpacked_filter_data, bias_shape, bias_data, output_shape,
                 output_data);
}

template <typename AccumScalar>
inline void FullyConnected(
    const FullyConnectedParams& params, const RuntimeShape& input_shape,
    const int16_t* input_data, const RuntimeShape& filter_shape,
    const int8_t* filter_data, const RuntimeShape& bias_shape,
    const AccumScalar* bias_data, const RuntimeShape& output_shape,
    int16_t* output_data) {
  const int32_t filter_offset = params.weights_offset;
  const int32_t output_multiplier = params.output_multiplier;
  const int output_shift = params.output_shift;
  const int32_t output_activation_min = params.quantized_activation_min;
  const int32_t output_activation_max = params.quantized_activation_max;
  TFLITE_DCHECK_GE(filter_shape.DimensionsCount(), 2);
  TFLITE_DCHECK_GE(output_shape.DimensionsCount(), 1);

  TFLITE_DCHECK_LE(output_activation_min, output_activation_max);
  const int filter_dim_count = filter_shape.DimensionsCount();
  const int output_dim_count = output_shape.DimensionsCount();
  const int batches = FlatSizeSkipDim(output_shape, output_dim_count - 1);
  const int output_depth = output_shape.Dims(output_dim_count - 1);
  TFLITE_DCHECK_LE(output_depth, filter_shape.Dims(filter_dim_count - 2));
  const int accum_depth = filter_shape.Dims(filter_dim_count - 1);
  for (int b = 0; b < batches; ++b) {
    for (int out_c = 0; out_c < output_depth; ++out_c) {
      AccumScalar acc = 0;
      for (int d = 0; d < accum_depth; ++d) {
        int32_t input_val = input_data[b * accum_depth + d];
        int32_t filter_val = filter_data[out_c * accum_depth + d];
        acc += (filter_val + filter_offset) * input_val;
      }
      if (bias_data) {
        acc += bias_data[out_c];
      }
      int32_t acc_scaled =
          MultiplyByQuantizedMultiplier(acc, output_multiplier, output_shift);
      acc_scaled = std::max(acc_scaled, output_activation_min);
      acc_scaled = std::min(acc_scaled, output_activation_max);
      output_data[out_c + output_depth * b] = static_cast<int16_t>(acc_scaled);
    }
  }
}

}  // namespace reference_integer_ops
}  // namespace tflite

#endif  // TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_INTEGER_OPS_FULLY_CONNECTED_H_
