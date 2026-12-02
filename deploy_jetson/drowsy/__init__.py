"""End-to-end driver drowsiness pipeline (SG1 -> SG2 + SG3 -> SG4 -> SG5) for the Jetson.

The subgroup modules are used unchanged from ``deploy_jetson/vendor/``.
This package only adds what the modules do not have yet: one shared camera
and landmark stage, the interface adapters between modules, the on-screen
alert, and the command-line runner.
"""
from .paths import DEPLOY_DIR, add_vendor_paths

add_vendor_paths()

__all__ = ["DEPLOY_DIR"]
