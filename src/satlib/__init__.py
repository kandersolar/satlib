from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version(__package__)
except PackageNotFoundError:
    __version__ = "0+unknown"

from satlib import (
    backtracking,
    diffusetracking,
    discretization,
    geometry,
    limits,
    plotting,
    tracking,
    twist,
    _trigd,
    _util,
)
