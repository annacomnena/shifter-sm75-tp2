"""Qwen4 MoE Shifter-format native CUDA recipe."""
from shifter.recipes.shifter.cuda import ShifterCudaRecipe


class Qwen4MoeRecipe(ShifterCudaRecipe):
    id = 'shifter/qwen4_moe/cuda'
    architecture = 'qwen4_moe'

    @staticmethod
    def region_type():
        from shifter.regions.shifter.qwen4_moe.cuda import Qwen4MoeRegions
        return Qwen4MoeRegions


RECIPE = Qwen4MoeRecipe()
