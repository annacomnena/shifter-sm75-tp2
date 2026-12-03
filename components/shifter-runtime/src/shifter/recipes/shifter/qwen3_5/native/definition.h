#pragma once

#include <map>

#include "shifter/weights/native/binder.h"
#include "shifter/weights/native/materializer.h"
#include "shifter/recipes/shared/native/common/moe/weights.h"
#include "shifter/recipes/shared/native/common/qwen/frontend/resources.h"
#include "shifter/recipes/shifter/qwen3_5/native/config.h"
#include "shifter/recipes/shifter/qwen3_5/native/weights.h"

namespace shifter_native::models::qwen3_5 {

struct InstanceInfo {
    std::string name;
};

// Immutable selected model semantics and representation descriptions. Resource bytes and
// geometry are owned here; no Reader, weight backing or execution address is borrowed.
class ModelDefinition {
public:
    ~ModelDefinition();
    ModelDefinition(const ModelDefinition&)            = delete;
    ModelDefinition& operator=(const ModelDefinition&) = delete;

    [[nodiscard]] const Config& config() const;
    [[nodiscard]] const LoadOptions& options() const;
    [[nodiscard]] const ModelWeights& weights() const;
    [[nodiscard]] const qwen::FrontendResources& resources() const;
    [[nodiscard]] const InstanceInfo& info() const;
    [[nodiscard]] const artifact::ArtifactId& artifact_id() const;
    [[nodiscard]] const artifact::MaterializationStats& resource_stats() const;
    [[nodiscard]] const artifact::ParameterReference& parameter(WeightId) const;
    [[nodiscard]] std::span<const WeightUse> uses(WeightId) const;
    [[nodiscard]] std::span<const BoundWeight> weight_data() const;
    [[nodiscard]] std::span<const moe::BankDescription> expert_banks() const;
    [[nodiscard]] ops::WeightInput input(WeightId) const;
    [[nodiscard]] ops::WeightInput input(WeightUseId) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    explicit ModelDefinition(std::unique_ptr<Impl>);
    friend std::shared_ptr<const ModelDefinition> read_definition(const artifact::Reader&,
                                                                  LoadOptions,
                                                                  const std::map<std::string, std::string>&);
    friend std::shared_ptr<const ModelDefinition> shard_definition_tp(
        const std::shared_ptr<const ModelDefinition>&, int tp_size, int tp_rank);
};

[[nodiscard]] std::shared_ptr<const ModelDefinition> read_definition(const artifact::Reader&,
                                                                     LoadOptions = {},
                                                                     const std::map<std::string, std::string>& = {});
[[nodiscard]] std::shared_ptr<const ModelDefinition> shard_definition_tp(
    const std::shared_ptr<const ModelDefinition>& full, int tp_size, int tp_rank);

} // namespace shifter_native::models::qwen3_5
