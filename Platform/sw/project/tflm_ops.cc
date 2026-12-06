#include "tflm_ops.h"

#include "npu_api.h"

void tflm_register_project_ops(ProjectOpResolver* resolver) {
#if NPU_ENABLE
    // runs once, before the interpreter is built
    npu_set_read_ahead(NPU_READ_AHEAD);
#endif
    resolver->AddAdd();
    resolver->AddBatchMatMul();
    resolver->AddCast();
    resolver->AddDequantize();
    resolver->AddFullyConnected();
    resolver->AddGather();
    resolver->AddMean();
    resolver->AddMul();
    resolver->AddQuantize();
    resolver->AddReshape();
    resolver->AddRsqrt();
    resolver->AddSoftmax();
    resolver->AddSquaredDifference();
    resolver->AddStridedSlice();
    resolver->AddSub();
    resolver->AddTanh();
    resolver->AddTranspose();
    resolver->AddRelu();
}