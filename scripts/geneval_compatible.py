import runpy
import sys
from pathlib import Path

from mmcv.ops.multi_scale_deform_attn import (
    MultiScaleDeformableAttnFunction,
    multi_scale_deformable_attn_pytorch
)

calls = 0

def compatible_attention(
    value,
    spatial_shapes,
    level_start_index,
    sampling_locations,
    attention_weights,
    im2col_step
):
    global calls
    calls += 1

    return multi_scale_deformable_attn_pytorch(
        value,
        spatial_shapes,
        sampling_locations.type_as(value),
        attention_weights.type_as(value)
    )

MultiScaleDeformableAttnFunction.apply = staticmethod(
    compatible_attention
)

print("Using MMCV PyTorch attention fallback.")

evaluator = Path(
    "data/external/geneval/evaluation/evaluate_images.py"
).resolve()

sys.path.insert(0, str(evaluator.parent))
sys.argv[0] = str(evaluator)

runpy.run_path(str(evaluator), run_name="__main__")

assert calls > 0

print("Compatible attention calls:", calls)
print("Evaluation completed successfully.")
