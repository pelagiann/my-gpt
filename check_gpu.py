import time, torch

print("torch", torch.__version__, "| cuda", torch.version.cuda)
assert torch.cuda.is_available(), "no GPU visible"
p = torch.cuda.get_device_properties(0)
print(f"{p.name} | {p.total_memory/2**30:.1f} GiB | bf16: {torch.cuda.is_bf16_supported()}")

# measure achieved matmul throughput (what training actually runs on)
n = 4096
for dtype in (torch.float32, torch.bfloat16):
    a = torch.randn(n, n, device="cuda", dtype=dtype)
    b = torch.randn(n, n, device="cuda", dtype=dtype)
    for _ in range(3): a @ b          # warm-up
    torch.cuda.synchronize()
    iters = 50
    t = time.perf_counter()
    for _ in range(iters): a @ b
    torch.cuda.synchronize()          # GPU runs async: wait before stopping clock
    dt = time.perf_counter() - t
    flops = 2 * n**3 * iters          # n^3 multiply-adds = 2n^3 FLOPs per matmul
    print(f"{str(dtype):15s} {flops/dt/1e12:6.1f} TFLOP/s")
