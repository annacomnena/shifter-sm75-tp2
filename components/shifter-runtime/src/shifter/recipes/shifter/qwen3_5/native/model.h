#pragma once

#include "shifter/recipes/shifter/qwen3_5/native/definition.h"
#include "shifter/recipes/shared/native/common/moe/weights.h"
#include "shifter/recipes/types/cuda/native/core/buffer.h"
#include "shifter/recipes/types/cuda/native/core/device.h"

namespace shifter_native::models::qwen3_5 {

class ResolvedLoadPlan;

struct ShardedWeightStorage {
    std::vector<DeviceBuffer> device_buffers;
    std::vector<WeightParent> parents;
    std::vector<artifact::MaterializedArtifact> expert_artifacts;
    std::vector<std::unique_ptr<moe::ResidentExpertBank>> resident_by_bank;
    artifact::MaterializationStats stats;
};

// Local immutable weight storage. Borrowers finish before its backing is released.
class ModelShard {
public:
    ~ModelShard();
    ModelShard(const ModelShard&)            = delete;
    ModelShard& operator=(const ModelShard&) = delete;

    [[nodiscard]] const WeightParent& device_object(artifact::ObjectHandle object) const {
        return backing_.device_parent(object);
    }

    [[nodiscard]] const ModelDefinition& definition() const { return *definition_; }

    [[nodiscard]] const BoundWeight& weight(WeightId id) const { return bound_.at(id.index); }

    [[nodiscard]] ops::WeightInput input(WeightId id) const { return weight_input(bound_, id); }

    [[nodiscard]] ops::WeightInput input(WeightUseId id) const { return weight_input(bound_, id); }

    [[nodiscard]] std::span<const BoundWeight> weight_data() const { return bound_; }

    [[nodiscard]] std::span<const ExpertBankSource> expert_banks() const { return banks_; }

    [[nodiscard]] const moe::ResidentExpertBank* resident_expert_bank(std::size_t index) const {
        if (!sharded_ || index >= sharded_->resident_by_bank.size()) return nullptr;
        return sharded_->resident_by_bank[index].get();
    }

    [[nodiscard]] const artifact::MaterializationStats& storage_stats() const {
        return sharded_ ? sharded_->stats : backing_.stats();
    }

private:
    friend std::unique_ptr<ModelShard> materialize_model(ResolvedLoadPlan&&, DeviceContext&,
                                                         const StartupObserver*, const artifact::DirectSqInputs*);
    friend std::unique_ptr<ModelShard> materialize_tp_shard(const artifact::Reader&,
                                                            const std::shared_ptr<const ModelDefinition>&,
                                                            DeviceContext&, int tp_size, int tp_rank);
    ModelShard(std::shared_ptr<const ModelDefinition>, artifact::MaterializedArtifact,
               std::vector<BoundWeight>, std::vector<ExpertBankSource>);
    ModelShard(std::shared_ptr<const ModelDefinition>, std::unique_ptr<ShardedWeightStorage>,
               std::vector<BoundWeight>, std::vector<ExpertBankSource>);

    std::shared_ptr<const ModelDefinition> definition_;
    artifact::MaterializedArtifact backing_;
    std::unique_ptr<ShardedWeightStorage> sharded_;
    std::vector<BoundWeight> bound_;
    std::vector<ExpertBankSource> banks_;
};

} // namespace shifter_native::models::qwen3_5
