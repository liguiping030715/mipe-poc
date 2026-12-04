import torch
import json
from pathlib import Path

assert torch.cuda.is_available(), "CUDA不可用"
assert torch.cuda.is_bf16_supported(), "BF16不可用"

torch.manual_seed(42)
torch.cuda.reset_peak_memory_stats()

x = torch.randn(
    1024, 1024,
    device="cuda",
    dtype=torch.bfloat16,
    requires_grad=True
)

y = x @ x.T
loss = y.float().square().mean()

loss.backward()
torch.cuda.synchronize()

assert torch.isfinite(loss).item()
assert x.grad is not None
assert torch.isfinite(x.grad).all().item()
assert x.grad.abs().max().item() > 0

free_mem, total_mem = torch.cuda.mem_get_info()

result = {
    "experiment": "P0-07",
    "gpu": torch.cuda.get_device_name(0),
    "torch": str(torch.__version__),
    "cuda": torch.version.cuda,
    "capability": list(torch.cuda.get_device_capability(0)),
    "bf16": True,
    "forward": True,
    "backward": True,
    "loss": loss.item(),
    "peak_memory_mib": round(
        torch.cuda.max_memory_allocated() / 1024**2, 2
    ),
    "free_memory_mib": round(free_mem / 1024**2, 2),
    "status": "PASS"
}

Path("results").mkdir(exist_ok=True)

Path("results/p0_gpu_test.json").write_text(
    json.dumps(result, indent=2),
    encoding="utf-8"
)

print(json.dumps(result, indent=2))
print("P0-07: PASS")
