# -*- coding: utf-8 -*-
from setuptools import setup, find_packages

setup(
    name="rta-ai",
    version="0.1.0",
    description="广告投放素材AI系统",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "fastapi>=0.109",
        "uvicorn>=0.27",
        "pydantic>=2.0",
        "pydantic-settings>=2.0",
        "aiohttp>=3.9",
        "redis>=5.0",
        "numpy>=1.26",
        "opencv-python-headless>=4.9",
        "Pillow>=10.0",
        "imagehash>=4.3",
        "scikit-learn>=1.4",
        "torch>=2.0",
        "transformers>=4.37",
    ],
)
