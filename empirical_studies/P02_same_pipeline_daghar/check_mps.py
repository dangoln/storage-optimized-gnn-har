import torch

print("=" * 70)
print("PyTorch Device Availability Check")
print("=" * 70)
print()

print(f"PyTorch version: {torch.__version__}")
print()

print("Device Availability:")
print("-" * 70)
print(f"CUDA available:        {torch.cuda.is_available()}")

# Check MPS
try:
    mps_available = torch.backends.mps.is_available()
    print(f"MPS available:         {mps_available}")
    
    if mps_available:
        try:
            mps_built = torch.backends.mps.is_built()
            print(f"MPS built:             {mps_built}")
        except:
            pass
except AttributeError:
    print(f"MPS available:         False (torch.backends.mps not found)")
    print("                       → Your PyTorch version may not support MPS")

print("-" * 70)
print()

# Recommended device
if torch.cuda.is_available():
    device = "cuda"
    print(f"✓ Recommended device: {device}")
elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
    device = "mps"
    print(f"✓ Recommended device: {device}")
else:
    device = "cpu"
    print(f"✓ Recommended device: {device}")
    print()
    print("Note: For Apple Silicon GPU support, you may need to:")
    print("1. Update PyTorch: pip install --upgrade torch torchvision")
    print("2. Or install nightly build: pip install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cpu")

print()
print("=" * 70)

# Try to create a tensor on MPS
if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
    print("\nTesting MPS device:")
    print("-" * 70)
    try:
        x = torch.randn(3, 3, device='mps')
        print("✓ Successfully created tensor on MPS device")
        print(f"  Tensor device: {x.device}")
    except Exception as e:
        print(f"✗ Failed to create tensor on MPS: {e}")
    print("-" * 70)
