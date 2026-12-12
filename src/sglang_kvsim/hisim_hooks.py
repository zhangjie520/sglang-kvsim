"""Lazy-loaded HiSim / `sglang-simulator` class hooks for agentic KV cache priority & session routing.

Forwards `custom_params["simulation"]["priority"]` and `session_id` (plus optional
`subagent_id` / `trajectory_id`) into SGLang `Req` and `RadixCache` / `UnifiedRadixCache`
via `hisim.hook.install_class_hooks`, without importing `sglang`, `torch`, or eagerly
installing hooks at module import time.
"""

from __future__ import annotations

import functools
import inspect
import threading
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Type

# ---------------------------------------------------------------------------
# Lazy / optional inheritance from `hisim.hook.BaseHook`
# ---------------------------------------------------------------------------

try:
    from hisim.hook import BaseHook as _HisimBaseHook  # type: ignore[import-not-found]

    HAS_HISIM_HOOK = True
except Exception:
    HAS_HISIM_HOOK = False

    class _HisimBaseHook:  # type: ignore[no-redef]
        """Fallback `BaseHook` matching `hisim/hook/base_hook.py`."""

        HOOK_CLASS_NAME: Optional[str] = None
        HOOK_MODULE_NAME: Optional[str] = None
        REGEX: bool = False

        def __init__(self) -> None:
            pass

        @classmethod
        def hook(cls, target: type) -> Any:
            raise NotImplementedError


_HOOK_TLS = threading.local()


def _get_custom_params(obj: Any) -> Optional[Dict[str, Any]]:
    """Extract `custom_params` dict from a request, sampling_params, or dict."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        if isinstance(obj.get("custom_params"), dict):
            return obj["custom_params"]
        if "simulation" in obj and isinstance(obj["simulation"], dict):
            return obj
        sp = obj.get("sampling_params")
        if sp is not None:
            return _get_custom_params(sp)
        return None

    sp = getattr(obj, "sampling_params", None)
    if sp is not None:
        cp = _get_custom_params(sp)
        if cp is not None:
            return cp

    cp = getattr(obj, "custom_params", None)
    if isinstance(cp, dict):
        return cp
    return None


def extract_agentic_simulation_metadata(
    obj: Any = None,
    args: Sequence[Any] = (),
    kwargs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Extract agentic priority & session metadata from SGLang/HiSim request payloads.

    Checks `custom_params["simulation"]` first (HiSim's canonical channel), then
    falls back to top-level `custom_params` keys.
    """
    candidates: List[Any] = []
    if obj is not None:
        candidates.append(obj)
    if kwargs:
        if "sampling_params" in kwargs:
            candidates.append(kwargs["sampling_params"])
        if "custom_params" in kwargs:
            candidates.append({"custom_params": kwargs["custom_params"]})
        candidates.append(kwargs)
    for item in args:
        if item is not None:
            candidates.append(item)

    custom_params: Optional[Dict[str, Any]] = None
    for cand in candidates:
        cp = _get_custom_params(cand)
        if cp is not None:
            custom_params = cp
            break

    if not custom_params:
        return {}

    sim_section = custom_params.get("simulation")
    sim_dict = sim_section if isinstance(sim_section, dict) else {}

    out: Dict[str, Any] = {}
    priority = sim_dict.get("priority", custom_params.get("priority"))
    if priority is not None:
        out["priority"] = int(priority)

    session_id = sim_dict.get("session_id", custom_params.get("session_id"))
    if session_id is not None:
        out["session_id"] = str(session_id)

    subagent_id = sim_dict.get("subagent_id", custom_params.get("subagent_id"))
    if subagent_id is not None:
        out["subagent_id"] = str(subagent_id)

    trajectory_id = sim_dict.get("trajectory_id", custom_params.get("trajectory_id"))
    if trajectory_id is not None:
        out["trajectory_id"] = str(trajectory_id)

    return out


def _apply_metadata_to_req(req: Any, meta: Dict[str, Any]) -> None:
    if not meta:
        return
    if "priority" in meta:
        try:
            setattr(req, "priority", int(meta["priority"]))
        except Exception:
            pass
    if "session_id" in meta:
        for attr in ("session_id", "agentic_session_id"):
            try:
                setattr(req, attr, str(meta["session_id"]))
            except Exception:
                pass
    if "subagent_id" in meta:
        try:
            setattr(req, "subagent_id", str(meta["subagent_id"]))
        except Exception:
            pass
    if "trajectory_id" in meta:
        try:
            setattr(req, "trajectory_id", str(meta["trajectory_id"]))
        except Exception:
            pass


def _signature_accepts_kwarg(fn: Any, kwarg_name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == kwarg_name and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


def _annotate_node_safe(result: Any, meta: Dict[str, Any]) -> None:
    if not meta:
        return
    candidates = result if isinstance(result, tuple) else (result,)
    for item in candidates:
        if item is None or isinstance(item, (int, float, str, bytes, bool)):
            continue
        if "session_id" in meta:
            for attr in ("session_id", "agentic_session_id"):
                try:
                    setattr(item, attr, meta["session_id"])
                except Exception:
                    pass
        if "subagent_id" in meta:
            try:
                setattr(item, "is_subagent", True)
            except Exception:
                pass


class C_AgenticPriorityHook(_HisimBaseHook):
    """HiSim `BaseHook` forwarding agentic `priority` and `session_id` into SGLang `Req` / `RadixCache`.

    Compatible with both `hisim.hook.install_class_hooks` and `sglang-simulator`.
    Targets SGLang's `Req`, `RadixCache`, and `UnifiedRadixCache` by default using
    anchored regex matching, and supports custom/dummy class targets via `.for_target(...)`.
    """

    HOOK_CLASS_NAME = r"^(Req|RadixCache|UnifiedRadixCache)$"
    HOOK_MODULE_NAME = (
        r"^sglang\.srt\."
        r"(managers\.(schedule_batch|req)|mem_cache\.(radix_cache|unified_radix_cache))$"
    )
    REGEX = True

    FORWARDED_REQ_COUNT: int = 0
    FORWARDED_CACHE_COUNT: int = 0
    LAST_METADATA: Dict[str, Any] = {}

    @classmethod
    def reset_counters(cls) -> None:
        cls.FORWARDED_REQ_COUNT = 0
        cls.FORWARDED_CACHE_COUNT = 0
        cls.LAST_METADATA = {}

    @classmethod
    def for_target(
        cls,
        class_name: str,
        module_name: str,
        *,
        regex: bool = False,
    ) -> Type["C_AgenticPriorityHook"]:
        """Create a targeted hook subclass for a specific class & module (e.g. custom or dummy)."""
        attrs = {
            "HOOK_CLASS_NAME": class_name,
            "HOOK_MODULE_NAME": module_name,
            "REGEX": regex,
        }
        return type(f"{cls.__name__}_{class_name}", (cls,), attrs)

    @classmethod
    def hook(cls, target: type) -> type:
        """Instrument `target` in-place (either a `Req`-like or `RadixCache`-like class)."""
        is_cache_like = any(
            hasattr(target, m) for m in ("cache_finished_req", "cache_unfinished_req", "insert")
        )

        if is_cache_like:
            cls._hook_radix_cache(target)
        else:
            cls._hook_req(target)
        return target

    @classmethod
    def _hook_req(cls, target: type) -> None:
        original_init = getattr(target, "__init__", None)
        if original_init is None:
            return

        @functools.wraps(original_init)
        def wrapped_init(self: Any, *args: Any, **kwargs: Any) -> None:
            original_init(self, *args, **kwargs)
            meta = extract_agentic_simulation_metadata(self, args=args, kwargs=kwargs)
            if meta:
                _apply_metadata_to_req(self, meta)
                C_AgenticPriorityHook.FORWARDED_REQ_COUNT += 1
                C_AgenticPriorityHook.LAST_METADATA = dict(meta)

        target.__init__ = wrapped_init  # type: ignore[misc]

    @classmethod
    def _hook_radix_cache(cls, target: type) -> None:
        for req_method_name in ("cache_finished_req", "cache_unfinished_req"):
            orig_req_method = getattr(target, req_method_name, None)
            if orig_req_method is None:
                continue

            def _make_req_wrapper(orig_fn: Any) -> Any:
                @functools.wraps(orig_fn)
                def wrapped_cache_req(self: Any, req: Any, *args: Any, **kwargs: Any) -> Any:
                    meta = extract_agentic_simulation_metadata(req)
                    if not meta:
                        # Fallback to attributes already attached on `req` by Req hook
                        meta = {}
                        prio = getattr(req, "priority", None)
                        if prio is not None:
                            meta["priority"] = int(prio)
                        sid = getattr(req, "session_id", None) or getattr(
                            req, "agentic_session_id", None
                        )
                        if sid is not None:
                            meta["session_id"] = str(sid)
                        sub = getattr(req, "subagent_id", None)
                        if sub is not None:
                            meta["subagent_id"] = str(sub)
                    else:
                        _apply_metadata_to_req(req, meta)

                    if meta:
                        C_AgenticPriorityHook.FORWARDED_CACHE_COUNT += 1
                        C_AgenticPriorityHook.LAST_METADATA = dict(meta)
                        if "session_id" in meta:
                            sessions_map = getattr(self, "_agentic_session_priorities", None)
                            if sessions_map is None:
                                sessions_map = {}
                                try:
                                    setattr(self, "_agentic_session_priorities", sessions_map)
                                except Exception:
                                    sessions_map = None
                            if sessions_map is not None and "priority" in meta:
                                sessions_map[meta["session_id"]] = meta["priority"]

                    prev_meta = getattr(_HOOK_TLS, "active_meta", None)
                    _HOOK_TLS.active_meta = meta
                    try:
                        return orig_fn(self, req, *args, **kwargs)
                    finally:
                        _HOOK_TLS.active_meta = prev_meta

                return wrapped_cache_req

            setattr(target, req_method_name, _make_req_wrapper(orig_req_method))

        orig_insert = getattr(target, "insert", None)
        if orig_insert is not None:
            accepts_priority = _signature_accepts_kwarg(orig_insert, "priority")
            accepts_session = _signature_accepts_kwarg(orig_insert, "session_id")
            try:
                insert_sig = inspect.signature(orig_insert)
            except (TypeError, ValueError):
                insert_sig = None

            @functools.wraps(orig_insert)
            def wrapped_insert(self: Any, *args: Any, **kwargs: Any) -> Any:
                meta: Dict[str, Any] = getattr(_HOOK_TLS, "active_meta", None) or {}
                if meta:
                    bound_args: Dict[str, Any] = {}
                    if insert_sig is not None:
                        try:
                            bound_args = dict(insert_sig.bind_partial(self, *args, **kwargs).arguments)
                        except TypeError:
                            bound_args = {}
                    if accepts_priority and "priority" in meta:
                        if "priority" not in bound_args:
                            kwargs["priority"] = int(meta["priority"])
                        elif "priority" in kwargs and kwargs["priority"] is None:
                            kwargs["priority"] = int(meta["priority"])
                    if accepts_session and "session_id" in meta:
                        if "session_id" not in bound_args:
                            kwargs["session_id"] = str(meta["session_id"])
                        elif "session_id" in kwargs and not kwargs["session_id"]:
                            kwargs["session_id"] = str(meta["session_id"])
                res = orig_insert(self, *args, **kwargs)
                _annotate_node_safe(res, meta)
                return res

            target.insert = wrapped_insert  # type: ignore[misc]


def get_agentic_priority_hook() -> Type[Any]:
    """Lazily resolve a `C_AgenticPriorityHook` bound to the live `hisim.hook.BaseHook` if importable."""
    try:
        from hisim.hook import BaseHook as LiveBaseHook  # type: ignore[import-not-found]
    except Exception:
        return C_AgenticPriorityHook

    if issubclass(C_AgenticPriorityHook, LiveBaseHook):
        return C_AgenticPriorityHook

    # Dynamically re-bind if `hisim` was added to `sys.path` after this module was imported.
    return type(
        "C_AgenticPriorityHook",
        (C_AgenticPriorityHook, LiveBaseHook),
        {
            "HOOK_CLASS_NAME": C_AgenticPriorityHook.HOOK_CLASS_NAME,
            "HOOK_MODULE_NAME": C_AgenticPriorityHook.HOOK_MODULE_NAME,
            "REGEX": C_AgenticPriorityHook.REGEX,
        },
    )


def install_agentic_hooks(
    extra_hooks: Optional[Iterable[Type[Any]]] = None,
) -> bool:
    """Install `C_AgenticPriorityHook` (and any extra hooks) via `hisim.hook.install_class_hooks`."""
    try:
        from hisim.hook import install_class_hooks  # type: ignore[import-not-found]
    except Exception:
        return False

    hooks: List[Type[Any]] = [get_agentic_priority_hook()]
    if extra_hooks:
        hooks.extend(extra_hooks)
    install_class_hooks(hooks)
    return True


def remove_agentic_hooks() -> bool:
    """Uninstall active HiSim class hooks via `hisim.hook.remove_class_hooks`."""
    try:
        from hisim.hook import remove_class_hooks  # type: ignore[import-not-found]
    except Exception:
        return False
    remove_class_hooks()
    return True
