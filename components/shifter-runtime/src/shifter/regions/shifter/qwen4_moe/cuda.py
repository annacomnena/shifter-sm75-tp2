"""Qwen4 MoE native CUDA region composition.

Qwen4 reuses Qwen3.5's attention, GDN and MLP boundaries verbatim -- the
checkpoint's layer_types are 30 linear_attention and 10 full_attention on the same
3:1 cadence with the same head geometry -- and adds the n-gram PLE block plus the
hyper-connection residual mixer. Those two are bound to cells that Qwen3.5 does
not define, so the shared four keep a single definition.
"""
from types import MappingProxyType

from shifter.regions.shared.cuda import CudaRegions, SHARED_MLP_BINDINGS
from shifter.regions.shifter.qwen3_5.cuda import QWEN_MIXER_BINDINGS

QWEN4_EXTRA_BINDINGS = MappingProxyType({
    'ple': 'shifter/regions/cuda/qwen4/ple-v1',
    'hyper_connection': 'shifter/regions/cuda/qwen4/hyper-connection-v1',
})

REGION_BINDINGS = MappingProxyType(
    {**QWEN_MIXER_BINDINGS, **SHARED_MLP_BINDINGS, **QWEN4_EXTRA_BINDINGS}
)


class Qwen4MoeRegions(CudaRegions):
    implementations = REGION_BINDINGS
