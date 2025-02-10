from setuptools import setup, find_packages

setup(
    name="dala",
    version="0.1.0",
    description="Dynamic Auction-based Language Agent (DALA)",
    author="Yijia Fan",
    author_email="yijia@example.com",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.1.0",
        "pytorch-lightning>=2.1.0",
        "numpy>=1.24.0",
        "pyyaml>=6.0",
        "omegaconf>=2.3.0",
        "tqdm>=4.66.0",
    ],
    extras_require={
        "openai": ["openai>=1.10.0", "tiktoken>=0.5.0"],
        "hf": ["transformers>=4.38.0", "datasets>=2.16.0"],
        "dev": ["pytest>=7.4.0", "pytest-cov>=4.1.0"],
    },
)
