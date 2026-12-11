"""Compatibility setuptools shim so `pip install -e .` works on older pip/setuptools too."""

from setuptools import find_packages, setup

setup(
    name="svel",
    version="1.0.0",
    description="SVEL: Scientific Verification Engine Layer — Autonomous Epistemic Falsification Architecture & Deterministic Reality Engines",
    author="Samar",
    author_email="aimlsamarr@gmail.com",
    license="MIT",
    python_requires=">=3.9",
    py_modules=["demo_verification_cage"],
    packages=find_packages(include=["backend", "backend.*", "svel", "svel.*"]),
    install_requires=[
        "numpy>=1.24.0",
        "scipy>=1.10.0",
        "pandas>=2.0.0",
        "sympy>=1.12.0",
        "networkx>=3.0",
        "pydantic>=2.0.0",
        "pydantic-settings>=2.0.0",
        "PyYAML>=6.0",
        "python-dotenv>=1.0.0",
        "tenacity>=8.2.0",
        "rich>=13.0.0",
        "python-dateutil>=2.8.2",
        "openai>=1.30.0",
        "anthropic>=0.30.0",
        "google-generativeai>=0.7.0",
        "google-genai>=0.3.0",
        "httpx>=0.27.0",
        "requests>=2.31.0",
        "aiohttp>=3.9.0",
        "aiofiles>=23.2.0",
        "Pillow>=10.0.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.13.0",
        "plotly>=5.18.0",
        "psutil>=5.9.0",
        "sqlalchemy>=2.0.0",
        "pytest>=7.4.0",
    ],
    entry_points={
        "console_scripts": [
            "svel=svel.cli:main",
            "svel-verify=demo_verification_cage:main",
        ]
    },
)
