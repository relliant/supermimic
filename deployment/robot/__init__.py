"""Onboard read-only twin and low-level teleoperation controller.

Nothing here touches hardware at import time: Unitree SDK2, MuJoCo and ONNX
Runtime are imported only by the entry points that need them, so contract and
diagnostic helpers stay usable on a desktop without those dependencies.
"""
