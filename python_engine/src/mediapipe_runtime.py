"""Load only MediaPipe Tasks APIs used by this engine.

MediaPipe 0.10.21 imports its legacy ``solutions`` package from the root
package initializer. That package imports ``matplotlib.pyplot`` even though
Mac-Me-In only uses Tasks Vision. A minimal root package shell lets us import
the official Tasks modules without importing legacy drawing helpers.
"""

import importlib.util
import sys
import types


def _install_package_shell():
    if "mediapipe" in sys.modules:
        return

    spec = importlib.util.find_spec("mediapipe")
    if spec is None or not spec.submodule_search_locations:
        raise ImportError("MediaPipe is not installed in this Python environment.")

    package = types.ModuleType("mediapipe")
    package.__file__ = spec.origin
    package.__package__ = "mediapipe"
    package.__path__ = list(spec.submodule_search_locations)
    package.__spec__ = spec
    sys.modules["mediapipe"] = package


_install_package_shell()

import mediapipe.python as _python_api
import mediapipe.tasks.python as _tasks_api

mp = types.SimpleNamespace(
    Image=_python_api.Image,
    ImageFormat=_python_api.ImageFormat,
    tasks=_tasks_api,
)
