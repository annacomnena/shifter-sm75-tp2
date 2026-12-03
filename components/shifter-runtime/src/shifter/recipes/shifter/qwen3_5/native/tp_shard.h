#pragma once

#include "shifter/recipes/shifter/qwen3_5/native/model.h"

#include <memory>

namespace shifter_native::models::qwen3_5 {

[[nodiscard]] std::unique_ptr<ModelShard> materialize_tp_shard(
    const artifact::Reader& reader, const std::shared_ptr<const ModelDefinition>& full_def,
    DeviceContext& device, int tp_size, int tp_rank);

} // namespace shifter_native::models::qwen3_5
