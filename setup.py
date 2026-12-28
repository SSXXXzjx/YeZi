from pathlib import Path

from setuptools import setup


# Keep package metadata in sync without including pip's editable self-install.
lines = Path(__file__).with_name("requirements.txt").read_text(encoding="utf-8").splitlines()
setup(install_requires=[line for line in map(str.strip, lines) if line and not line.startswith(("#", "-"))])
