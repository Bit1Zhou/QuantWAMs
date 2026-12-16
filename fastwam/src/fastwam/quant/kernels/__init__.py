"""Custom Triton kernels for the SGPTQ runtime.

Optional: everything here is guarded so that a missing/incompatible Triton
install degrades to the reference PyTorch path rather than breaking import.
"""
