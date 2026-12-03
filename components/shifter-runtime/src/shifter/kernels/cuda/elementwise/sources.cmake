target_sources(shifter_native_ops PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/elementwise/add_bias.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/elementwise/cast.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/elementwise/scalar.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/elementwise/position.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/elementwise/residual_add.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/elementwise/p2p_allreduce.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/elementwise/gelu.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/elementwise/silu_mul.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/elementwise/sigmoid_mul.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/elementwise/sum_contributions.cu"
)
