# Build settings for the BERT-Medium model (read by sw/Makefile).
MODEL_DIR := models
MODEL_FILE := bert_medium_int8.tflite
MODEL_PROFILE := bert_stream_fe
TENSOR_ARENA_SIZE := 8000000
TARGET_PREFIX := riscv64-unknown-elf
USE_SOFTWARE_CFU := 0
