"""STS-01 User Interface Package (Flet-powered)."""

import inspect
import flet.controls.core.gesture_detector as _gd


def _patch_gesture_events() -> None:
    for cls in (_gd.PointerEvent, _gd.LongPressMoveUpdateEvent):
        orig = cls.__init__
        sig = inspect.signature(orig)

        def _make_wrapper(orig_fn, sig_obj):
            def wrapper(self, *args, **kwargs):
                for name, param in sig_obj.parameters.items():
                    if name in ("self", "args", "kwargs"):
                        continue
                    if param.default is inspect.Parameter.empty and name not in kwargs:
                        if "position" in name or "offset" in name:
                            kwargs[name] = kwargs.get("local_position") or kwargs.get("global_position")
                        elif "timestamp" in name or "device" in name:
                            kwargs[name] = 0
                        elif "pressure" in name:
                            kwargs[name] = 1.0
                        elif "kind" in name:
                            kwargs[name] = "mouse"
                        else:
                            kwargs[name] = 0.0
                return orig_fn(self, *args, **kwargs)
            return wrapper

        cls.__init__ = _make_wrapper(orig, sig)


_patch_gesture_events()

from sts01.ui.app import WorkstationApp, main_flet

__all__ = ["WorkstationApp", "main_flet"]
