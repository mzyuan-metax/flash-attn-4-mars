from setuptools import setup, find_packages
import os

BASE_VERSION = "0.2.0"
HPCC_VERSION = os.environ.get("MARS_HPCC_VERSION", "3.10.2.6")
TORCH_VERSION = os.environ.get("FA4_TORCH_VERSION", "2.13")
VERSION = os.environ.get(
    "FA4_WHEEL_VERSION",
    f"{BASE_VERSION}+mars{HPCC_VERSION}torch{TORCH_VERSION}")

setup(
    name="flash-attn-4-mars",
    version=VERSION,
    description="FlashAttention-4 public API implemented on Mars GPU (hctlass/cute + htcc)",
    packages=find_packages(include=["flash_attn_4_mars", "flash_attn_4_mars.*"]),
    python_requires=">=3.10",
    install_requires=["torch", "packaging"],
)
