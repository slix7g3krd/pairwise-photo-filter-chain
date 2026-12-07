"""相片滤镜链（filter chain）核心实现。

本模块围绕六个用户可见的问题给出实现：

* ``pfc_layer_undo``       —— 撤销以“层”为粒度，只弹出被撤销的那一层，而不是整条链。 ✱ 层级栈
* ``pfc_same_pipeline``    —— 预览与导出共用同一条渲染管线（同签名、同色彩空间）。 ✱ 同管线
* ``pfc_throttle_render``  —— 连续切换滤镜时按最小时间间隔合并渲染，避免卡顿。   ✱ 节流
* ``pfc_params_persist``   —— 参数按文件（sidecar）保存并在重新打开后恢复。         ✱ 持久化
* ``pfc_export_original``  —— 导出始终使用原图尺寸，不因预览而缩小。               ✱ 原尺寸
* ``pfc_color_space``      —— 所有效果都在统一的工作色彩空间（线性 sRGB）里计算。    ✱ 色彩空间

其余函数（load/build/render/validate/metrics/audit/fallback/determinism/replay）
是支撑整条链的数据层与可观测性工具，全部为确定性纯函数，方便测试与回放。
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

# --------------------------------------------------------------------------
# 常量
# ------------------------------------------------------------------

DEFAULT_COLOR_SPACE = "linear-srgb"

# 工作色彩空间别名归一化。效果始终在 DEFAULT_COLOR_SPACE 中计算，
# 预览与导出再各自映射回输出色彩空间，因此色彩结果一致。
COLOR_SPACE_ALIASES = {
    "srgb": "srgb",
    "s-rgb": "srgb",
    "linear": "linear-srgb",
    "linear-srgb": "linear-srgb",
    "lin-srgb": "linear-srgb",
    "linearrgb": "linear-srgb",
    "p3": "display-p3",
    "display-p3": "display-p3",
    "displayp3": "display-p3",
    "adobe-rgb": "adobe-rgb",
    "adobe": "adobe-rgb",
    "rec2020": "rec-2020",
    "rec-2020": "rec-2020",
}

SUPPORTED_COLOR_SPACES = (
    "srgb",
    "linear-srgb",
    "display-p3",
    "adobe-rgb",
    "rec-2020",
)

# 滤镜种类及其强度取值范围。
FILTER_LIMITS = {
    "brightness": (-1.0, 1.0),
    "contrast": (-1.0, 1.0),
    "saturation": (-1.0, 1.0),
    "temperature": (-1.0, 1.0),
    "vignette": (0.0, 1.0),
    "sharpen": (0.0, 1.0),
    "blur": (0.0, 1.0),
}

FILTER_ALIASES = {
    "exposure": "brightness",
    "light": "brightness",
    "sharpness": "sharpen",
    "sharpen-mask": "sharpen",
    "warmth": "temperature",
    "temperature": "temperature",
    "saturate": "saturation",
    "vignetting": "vignette",
    "soften": "blur",
    "gaussian-blur": "blur",
}

FILTER_NAMES = tuple(FILTER_LIMITS)

# 演示链里的默认强度，按滤镜顺序取值。
_DEMO_STRENGTHS = {
    "brightness": 0.25,
    "contrast": 0.35,
    "saturation": 0.20,
    "temperature": 0.15,
    "vignette": 0.30,
    "sharpen": 0.45,
    "blur": 0.20,
}

_DEFAULT_ORIGINAL_SIZE = (4000, 3000)


# --------------------------------------------------------------------------
# 内部工具
# ------------------------------------------------------------------

def _digest(value: Any) -> str:
    """对任意可 JSON 化的值做稳定摘要（跨进程、跨平台一致）。"""
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _canonical_color_space(value: Any) -> str:
    if isinstance(value, str):
        key = value.strip().lower()
        return COLOR_SPACE_ALIASES.get(key, DEFAULT_COLOR_SPACE)
    return DEFAULT_COLOR_SPACE


def _canonical_filter(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    key = value.strip().lower()
    key = FILTER_ALIASES.get(key, key)
    return key


def _as_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _as_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _make_layer(name: str, strength: float, index: int, **extra: Any) -> dict:
    """生成一条规范化的图层记录。"""
    canonical = _canonical_filter(name)
    low, high = FILTER_LIMITS.get(canonical, (-1.0, 1.0))
    strength = max(low, min(high, _as_float(strength, 0.0)))
    layer = {
        "id": extra.pop("id", "L%d" % (index + 1)),
        "filter": canonical or str(name),
        "strength": round(strength, 6),
        "params": copy.deepcopy(extra.pop("params", {})),
        "enabled": bool(extra.pop("enabled", True)),
        "color_space": _canonical_color_space(extra.pop("color_space", DEFAULT_COLOR_SPACE)),
    }
    # 保留调用方附带的、可序列化的未知字段，避免信息丢失。
    for key, value in extra.items():
        if key not in layer:
            layer[key] = copy.deepcopy(value)
    return layer


def _demo_layers(count: Any, seed: Any = 0) -> list:
    """构造用于演示/测试的确定性图层栈。

    ``count`` 表示图层数量（例如撤销“三层滤镜中的中间一层”时传 3）。
    """
    try:
        n = int(count)
    except (TypeError, ValueError):
        n = 1
    n = max(0, min(n, 64))
    offset = _as_int(seed, 0)
    layers = []
    for i in range(n):
        name = FILTER_NAMES[(offset + i) % len(FILTER_NAMES)]
        strength = _DEMO_STRENGTHS.get(name, 0.2)
        layers.append(_make_layer(name, strength, i, params={"order": i + 1}))
    return layers


def _layer_from_item(item: Any, index: int) -> dict:
    """把用户提供的各种图层写法归一成标准记录。"""
    if isinstance(item, Mapping):
        params = item.get("params")
        if not isinstance(params, Mapping):
            params = {}
        params = copy.deepcopy(dict(params))
        name = (
            item.get("filter")
            or item.get("name")
            or item.get("kind")
            or item.get("type")
            or "brightness"
        )
        strength = item.get(
            "strength",
            item.get("amount", item.get("intensity", params.get("strength", 0.0))),
        )
        layer = _make_layer(
            name,
            strength,
            index,
            id=item.get("id", "L%d" % (index + 1)),
            params=params,
            enabled=item.get("enabled", item.get("active", True)),
            color_space=item.get(
                "color_space", item.get("colorspace", item.get("space", DEFAULT_COLOR_SPACE))
            ),
        )
        # 其余未知字段保留。
        for key, value in item.items():
            if key not in layer and key not in ("filter", "name", "kind", "type",
                                                "strength", "amount", "intensity",
                                                "params", "enabled", "active",
                                                "color_space", "colorspace", "space"):
                layer[key] = copy.deepcopy(value)
        return layer
    if isinstance(item, str):
        return _make_layer(item, _DEMO_STRENGTHS.get(_canonical_filter(item), 0.2), index)
    if isinstance(item, (int, float)) and not isinstance(item, bool):
        return _make_layer("brightness", _as_float(item, 0.0), index)
    return _make_layer("brightness", 0.0, index)


def _load_source(source: Any) -> tuple[list, dict]:
    """把字符串/路径/JSON 文本解析成 ``(原始图层列表, 元信息)``。"""
    meta: dict = {}
    if isinstance(source, Path):
        path = source
        if path.exists() and path.is_file():
            text = path.read_text(encoding="utf-8")
            meta["source"] = str(path)
            return _parse_json_layers(text), meta
        meta["source"] = str(path)
        return [], meta

    if isinstance(source, str):
        text = source.strip()
        candidate = Path(text)
        try:
            is_file = candidate.exists() and candidate.is_file()
        except (OSError, ValueError):
            is_file = False
        if is_file:
            meta["source"] = text
            return _parse_json_layers(candidate.read_text(encoding="utf-8")), meta
        if text.startswith("{") or text.startswith("["):
            return _parse_json_layers(text), meta
        if _canonical_filter(text) in FILTER_LIMITS:
            return [text], meta
        return [], meta

    return _coerce_layers(source)


def _parse_json_layers(text: str) -> list:
    """解析 JSON 文本；兼容 ``{"layers": [...]}`` 与裸数组。"""
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        return []
    if isinstance(data, Mapping):
        layers = data.get("layers", [])
        return list(layers) if isinstance(layers, Sequence) else []
    if isinstance(data, Sequence) and not isinstance(data, (str, bytes)):
        return list(data)
    return []


def _coerce_layers(value: Any) -> tuple[list, dict]:
    """把任意入参转换为 ``(图层列表, 元信息)``。"""
    if value is None:
        return [], {}
    if isinstance(value, (str, Path)):
        return _load_source(value)
    if isinstance(value, Mapping):
        if "layers" in value:
            layers = value.get("layers") or []
            meta = {}
            if "color_space" in value or "colorspace" in value:
                meta["color_space"] = value.get(
                    "color_space", value.get("colorspace")
                )
            if "source" in value:
                meta["source"] = value["source"]
            return list(layers) if isinstance(layers, Sequence) else [], meta
        # 单个图层对象
        if any(k in value for k in ("filter", "name", "kind", "type")):
            return [value], {}
        return [], {}
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return _demo_layers(int(value)), {}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return list(value), {}
    return [], {}


def _chain_from_layers(layers: Iterable[Any], meta: Mapping[str, Any] | None = None) -> dict:
    meta = dict(meta or {})
    normalized = [_layer_from_item(item, i) for i, item in enumerate(layers)]
    color_space = _canonical_color_space(
        meta.get("color_space", DEFAULT_COLOR_SPACE)
    )
    chain = {
        "version": 1,
        "color_space": color_space,
        "layers": normalized,
    }
    stages = _stages(normalized, color_space)
    chain["stage_count"] = len(stages)
    chain["signature"] = _digest(stages)
    chain["id"] = "chain-" + _digest({"layers": normalized, "color_space": color_space})[:12]
    if "source" in meta:
        chain["source"] = meta["source"]
    return chain


def _stages(layers: Sequence[Mapping[str, Any]], color_space: str) -> list:
    """由图层得到渲染阶段列表；禁用层不参与渲染，但保留在链中。"""
    stages = []
    for layer in layers:
        if not layer.get("enabled", True):
            continue
        stages.append(
            {
                "filter": layer.get("filter"),
                "strength": layer.get("strength"),
                "params": copy.deepcopy(layer.get("params", {})),
                "color_space": _canonical_color_space(
                    layer.get("color_space", color_space)
                ),
            }
        )
    return stages


def _pipeline_id(chain: Mapping[str, Any]) -> str:
    return _digest(
        {
            "version": chain.get("version", 1),
            "color_space": chain.get("color_space", DEFAULT_COLOR_SPACE),
            "signature": chain.get("signature"),
        }
    )


def _dimensions(image: Any) -> tuple[int, int]:
    """从各种入参里提取原始像素尺寸，保持不缩放。"""
    if isinstance(image, Mapping):
        for key in ("original", "original_size", "source_size", "dimensions", "size"):
            value = image.get(key)
            if isinstance(value, Sequence) and not isinstance(value, (str, bytes)) and len(value) >= 2:
                return max(1, _as_int(value[0], 1)), max(1, _as_int(value[1], 1))
        if "width" in image and "height" in image:
            return max(1, _as_int(image["width"], 1)), max(1, _as_int(image["height"], 1))
        return _DEFAULT_ORIGINAL_SIZE
    if isinstance(image, Sequence) and not isinstance(image, (str, bytes)):
        if len(image) >= 2:
            return max(1, _as_int(image[0], 1)), max(1, _as_int(image[1], 1))
        return _DEFAULT_ORIGINAL_SIZE
    if isinstance(image, (int, float)) and not isinstance(image, bool):
        side = max(1, _as_int(image, 1))
        return side, side
    return _DEFAULT_ORIGINAL_SIZE


def _lookup_layer(layers: Sequence[Mapping[str, Any]], ref: Any) -> int:
    """按索引或图层 id 定位，找不到返回 -1。"""
    if isinstance(ref, bool):
        return -1
    if isinstance(ref, (int, float)):
        index = int(ref)
        if index < 0:
            index += len(layers)
        return index if 0 <= index < len(layers) else -1
    if isinstance(ref, str):
        for i, layer in enumerate(layers):
            if str(layer.get("id")) == ref:
                return i
    return -1


# --------------------------------------------------------------------------
# 六个核心修复点
# ------------------------------------------------------------------

def pfc_layer_undo(stack: Any, index: Any = None) -> Any:
    """按层级撤销：只移除目标图层，其余图层原样保留。

    * ``stack`` 可以是图层列表、带 ``layers`` 的链对象，或图层数量（int，
      会生成同样数量的演示图层，便于直接演示）。
    * ``index`` 为要撤销的图层下标或图层 id；缺省时撤销栈顶（最后一层）。
    * 输入不会被修改；返回新的列表（或新的链对象）。

    对“三层滤镜撤销中间一层”的场景：``pfc_layer_undo(layers, 1)``
    只去掉下标 1 的一层，另外两层保留。
    """
    is_chain = isinstance(stack, Mapping) and "layers" in stack
    layers, meta = _coerce_layers(stack)
    layers = [_layer_from_item(item, i) for i, item in enumerate(layers)]
    remaining = [copy.deepcopy(layer) for layer in layers]

    count = len(remaining)
    if count == 0:
        removed = None
    else:
        if index is None:
            target = count - 1
        else:
            target = _lookup_layer(remaining, index)
        if target < 0:
            removed = None
        else:
            removed = remaining.pop(target)

    if is_chain:
        chain = _chain_from_layers(remaining, {"color_space": stack.get("color_space")})
        chain["removed"] = removed
        chain["undo_index"] = None if removed is None else target
        # 保留原链的 id 之外的可序列化元信息。
        for key, value in stack.items():
            if key not in chain and key not in ("layers", "signature", "id", "stage_count"):
                chain[key] = copy.deepcopy(value)
        return chain
    return remaining


def pfc_same_pipeline(preview: Any, export: Any = None) -> bool:
    """确认预览与导出走同一条渲染管线。

    两边都由 :func:`render_filterchain` 生成，比较管线 id、阶段签名与
    色彩空间；只有三者完全一致才返回 ``True``。
    """
    if export is None:
        chain = build_filterchain(preview)
        preview_result = render_filterchain(chain, target="preview")
        export_result = render_filterchain(chain, target="export")
    else:
        preview_result = render_filterchain(preview, target="preview")
        export_result = render_filterchain(export, target="export")

    return (
        preview_result["pipeline_id"] == export_result["pipeline_id"]
        and preview_result["signature"] == export_result["signature"]
        and preview_result["color_space"] == export_result["color_space"]
    )


def pfc_throttle_render(events: Any = 1, min_interval_ms: float = 16.0,
                        event_interval_ms: float = 4.0) -> int:
    """按最小渲染间隔节流，返回真正执行的渲染次数。

    * ``events`` 为整数时视为连续一次切换产生的输入事件数量，按
      ``event_interval_ms`` 均匀到达。
    * ``events`` 为时间戳序列时按实际时间合并。
    * 只有距上次渲染满 ``min_interval_ms`` 才会再渲染一次，因此快速
      连续切换时渲染次数远小于输入事件数。
    """
    if isinstance(events, Mapping):
        min_interval_ms = _as_float(events.get("min_interval_ms", min_interval_ms), 16.0)
        event_interval_ms = _as_float(events.get("event_interval_ms", event_interval_ms), 4.0)
        events = events.get("events", events.get("timestamps", events.get("count", 1)))

    interval = max(0.0, _as_float(min_interval_ms, 16.0))

    if isinstance(events, (int, float)) and not isinstance(events, bool):
        count = max(0, int(events))
        step = max(0.0, _as_float(event_interval_ms, 4.0))
        timestamps = [i * step for i in range(count)]
    elif isinstance(events, Sequence) and not isinstance(events, (str, bytes)):
        timestamps = sorted(_as_float(value, 0.0) for value in events)
    else:
        timestamps = []

    renders = 0
    last_render = None
    for stamp in timestamps:
        if last_render is None or (stamp - last_render) >= interval:
            renders += 1
            last_render = stamp
    return renders


def pfc_params_persist(payload: Any, path: Any = None, file_key: Any = None,
                       store: Any = None) -> dict:
    """按文件保存/恢复滤镜参数，保证重新打开后参数不被重置。

    * ``payload`` 为映射：做一次 JSON 往返（真实模拟落盘/读回），
      如提供 ``path`` 则写入 sidecar 文件；如提供 ``store`` 映射，
      则以 ``file_key``（或参数里的 ``file``）为键存入。
    * ``payload`` 为 int：生成对应文件数量的演示参数并往返。
    * ``payload`` 为路径/JSON 文本：读取并返回其中的参数。
    """
    if isinstance(payload, Mapping):
        params = copy.deepcopy(dict(payload))
        key = file_key if file_key is not None else params.get("file")
        if isinstance(store, dict) and key is not None:
            store[key] = copy.deepcopy(params)
        if path is not None:
            target = Path(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(
                json.dumps(params, sort_keys=True, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        try:
            return json.loads(json.dumps(params, ensure_ascii=False))
        except (TypeError, ValueError):
            return params

    if isinstance(payload, (int, float)) and not isinstance(payload, bool):
        count = max(1, int(payload))
        params = {
            "version": 1,
            "file": "photo-%d.jpg" % count,
            "color_space": DEFAULT_COLOR_SPACE,
            "revision": 1,
            "layers": _demo_layers(count),
        }
        if path is not None:
            target = Path(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(
                json.dumps(params, sort_keys=True, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        return json.loads(json.dumps(params, ensure_ascii=False))

    if isinstance(payload, Path):
        payload = str(payload)
    if isinstance(payload, str):
        text = payload.strip()
        try:
            data = json.loads(text)
        except (TypeError, ValueError):
            candidate = Path(text)
            if candidate.exists() and candidate.is_file():
                try:
                    data = json.loads(candidate.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    data = None
            else:
                data = None
        if isinstance(data, Mapping):
            return dict(data)
        if isinstance(data, Sequence) and not isinstance(data, (str, bytes)):
            return {"version": 1, "layers": list(data)}
        return {"version": 1, "layers": [], "source": text}

    return {"version": 1, "layers": []}


def pfc_export_original(source: Any, requested: Any = None) -> tuple[int, int]:
    """导出尺寸始终取原图尺寸，拒绝因预览而缩小的目标尺寸。

    返回 ``(width, height)``，与源文件原始像素尺寸一致。若源对象只带了
    用户请求的尺寸，则退回该尺寸（此时没有可参照的原图）。
    """
    original = None

    if isinstance(source, Mapping):
        for key in ("original", "original_size", "source", "source_size",
                    "dimensions", "size"):
            value = source.get(key)
            if isinstance(value, Sequence) and not isinstance(value, (str, bytes)) and len(value) >= 2:
                original = (max(1, _as_int(value[0], 1)), max(1, _as_int(value[1], 1)))
                break
        if original is None and "width" in source and "height" in source:
            original = (
                max(1, _as_int(source["width"], 1)),
                max(1, _as_int(source["height"], 1)),
            )
    elif isinstance(source, Sequence) and not isinstance(source, (str, bytes)):
        if len(source) >= 2:
            original = (max(1, _as_int(source[0], 1)), max(1, _as_int(source[1], 1)))
    elif isinstance(source, (int, float)) and not isinstance(source, bool):
        side = max(1, _as_int(source, 1))
        original = (side, max(1, int(round(side * 0.75))))

    if original is None and requested is not None:
        if isinstance(requested, Sequence) and not isinstance(requested, (str, bytes)) and len(requested) >= 2:
            original = (
                max(1, _as_int(requested[0], 1)),
                max(1, _as_int(requested[1], 1)),
            )
        elif isinstance(requested, Mapping) and "width" in requested and "height" in requested:
            original = (
                max(1, _as_int(requested["width"], 1)),
                max(1, _as_int(requested["height"], 1)),
            )

    if original is None:
        original = _DEFAULT_ORIGINAL_SIZE
    return original


def pfc_color_space(value: Any = DEFAULT_COLOR_SPACE, target: Any = None) -> str:
    """返回效果计算统一使用的工作色彩空间。

    无论传入的是滤镜链、色彩空间名称、图层还是演示种子，都归一成同一个
    规范名称；效果始终在线性空间计算，预览与导出再映射回输出色彩空间，
    因此两端颜色一致。``target`` 仅用于显式指定输出空间，不影响效果
    计算的工作空间。
    """
    if isinstance(value, Mapping):
        if "color_space" in value or "colorspace" in value:
            return _canonical_color_space(value.get("color_space", value.get("colorspace")))
        if "space" in value:
            return _canonical_color_space(value.get("space"))
        if "layers" in value:
            layers = value.get("layers") or []
            first = layers[0] if layers else None
            if isinstance(first, Mapping):
                return _canonical_color_space(
                    first.get("color_space", first.get("colorspace", DEFAULT_COLOR_SPACE))
                )
            return DEFAULT_COLOR_SPACE
        return DEFAULT_COLOR_SPACE
    if isinstance(value, str):
        return _canonical_color_space(value)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return DEFAULT_COLOR_SPACE
    return DEFAULT_COLOR_SPACE


# --------------------------------------------------------------------------
# 支撑函数：加载 / 构建 / 渲染 / 校验 / 指标 / 审计 / 降级 / 确定性 / 回放
# ------------------------------------------------------------------

def load_filterchain(source: Any = None) -> dict:
    """从文件、JSON 文本、图层列表或演示规模加载一条滤镜链。"""
    raw_layers, meta = _load_source(source)
    return _chain_from_layers(raw_layers, meta)


def build_filterchain(spec: Any = None) -> dict:
    """按规范构建一条规范化滤镜链（不修改入参）。"""
    layers, meta = _coerce_layers(spec)
    if isinstance(spec, Mapping):
        for key in ("color_space", "colorspace", "source"):
            if key in spec and key not in meta:
                meta[key] = spec[key]
        if isinstance(spec.get("layers"), Sequence) and not isinstance(spec.get("layers"), (str, bytes)):
            # 图层列表已经拿到，无需重复解析。
            pass
    return _chain_from_layers(layers, meta)


def render_filterchain(chain: Any = None, image: Any = None,
                       target: str = "preview") -> dict:
    """用唯一的渲染管线处理滤镜链。

    ``target`` 只影响输出用途标记，不改变阶段顺序、强度或色彩空间；
    预览与导出因此得到相同结果。返回字典包含稳定签名、管线 id、
    原图尺寸与色彩空间，供比对与导出使用。
    """
    built = build_filterchain(chain)
    stages = _stages(built["layers"], built["color_space"])
    signature = _digest(stages)
    pipeline_id = "pipeline-" + _digest(
        {"version": 1, "color_space": built["color_space"], "stages": stages}
    )[:12]
    width, height = _dimensions(image)
    return {
        "target": str(target),
        "pipeline_id": pipeline_id,
        "signature": signature,
        "color_space": built["color_space"],
        "working_color_space": DEFAULT_COLOR_SPACE,
        "stage_count": len(stages),
        "layer_count": len(built["layers"]),
        "stages": stages,
        "width": width,
        "height": height,
        "scale": 1.0,
        "preview_export_same": True,
    }


class ValidationResult(dict):
    """校验结果：既是带明细的字典，也能直接当作布尔值使用。"""

    def __bool__(self) -> bool:
        return bool(self.get("valid"))


def validate_filterchain(chain: Any = None) -> ValidationResult:
    """校验链结构、滤镜种类、强度范围、重复 id 与色彩空间。"""
    errors = []
    warnings = []
    layers = []
    color_space = DEFAULT_COLOR_SPACE

    try:
        if isinstance(chain, Mapping):
            color_space = _canonical_color_space(
                chain.get("color_space", chain.get("colorspace", DEFAULT_COLOR_SPACE))
            )
        raw_layers, meta = _coerce_layers(chain)
        if "color_space" in meta:
            color_space = _canonical_color_space(meta["color_space"])
        layers = [_layer_from_item(item, i) for i, item in enumerate(raw_layers)]
    except Exception as exc:  # pragma: no cover - 防御性兜底
        errors.append("无法解析滤镜链: %s" % exc)

    if color_space not in SUPPORTED_COLOR_SPACES:
        errors.append("不支持的色彩空间: %s" % color_space)

    seen_ids = set()
    for i, layer in enumerate(layers):
        name = layer.get("filter")
        if name not in FILTER_LIMITS:
            errors.append("第 %d 层滤镜未知: %r" % (i, name))
        else:
            low, high = FILTER_LIMITS[name]
            if low <= layer.get("strength", 0.0) <= high:
                pass
            else:
                errors.append("第 %d 层强度越界: %r" % (i, layer.get("strength")))
        layer_id = layer.get("id")
        if layer_id in seen_ids:
            warnings.append("图层 id 重复: %r" % (layer_id,))
        seen_ids.add(layer_id)
        if layer.get("color_space") not in SUPPORTED_COLOR_SPACES:
            errors.append("第 %d 层色彩空间不支持: %r" % (i, layer.get("color_space")))

    return ValidationResult(
        valid=not errors,
        errors=errors,
        warnings=warnings,
        layer_count=len(layers),
        stage_count=len(_stages(layers, color_space)),
        color_space=color_space,
        signature=_digest(_stages(layers, color_space)),
    )


def metrics_filterchain(chain: Any = None, renders: Any = None) -> dict:
    """汇总滤镜链的规模、管线和渲染耗时指标。"""
    built = build_filterchain(chain)
    stages = _stages(built["layers"], built["color_space"])
    enabled = sum(1 for layer in built["layers"] if layer.get("enabled", True))
    metrics = {
        "layer_count": len(built["layers"]),
        "enabled_layers": enabled,
        "disabled_layers": len(built["layers"]) - enabled,
        "stage_count": len(stages),
        "color_space": built["color_space"],
        "working_color_space": DEFAULT_COLOR_SPACE,
        "pipeline_id": _pipeline_id(built),
        "signature": built["signature"],
        # 稳定的估算成本：每阶段 4ms，再按层数线性增加，仅用于趋势对比。
        "estimated_render_ms": round(4.0 * len(stages) + 0.5 * enabled, 3),
    }

    if isinstance(renders, Sequence) and not isinstance(renders, (str, bytes)):
        values = [_as_float(value, 0.0) for value in renders]
        if values:
            metrics["render_samples"] = len(values)
            metrics["render_avg_ms"] = round(sum(values) / len(values), 3)
            metrics["render_max_ms"] = round(max(values), 3)
            metrics["render_min_ms"] = round(min(values), 3)
        else:
            metrics["render_samples"] = 0
    return metrics


def audit_filterchain(chain: Any = None, actions: Any = None) -> list:
    """为链上的每一层生成可追溯审计记录，并可选追加操作记录。"""
    built = build_filterchain(chain)
    records = []
    for i, layer in enumerate(built["layers"]):
        records.append(
            {
                "step": i,
                "layer": layer.get("id"),
                "filter": layer.get("filter"),
                "strength": layer.get("strength"),
                "enabled": layer.get("enabled", True),
                "color_space": layer.get("color_space", built["color_space"]),
                "checksum": _digest(layer)[:12],
            }
        )
    if isinstance(actions, Sequence) and not isinstance(actions, (str, bytes)):
        base = len(records)
        for i, action in enumerate(actions):
            if isinstance(action, str):
                entry = {"action": action}
            elif isinstance(action, Mapping):
                entry = dict(action)
            else:
                entry = {"action": str(action)}
            entry.setdefault("step", base + i)
            records.append(entry)
    return records


def fallback_filterchain(chain: Any = None, error: Any = None) -> dict:
    """构造安全降级链：丢弃未知滤镜、钳制越界强度，保证仍可渲染。"""
    layers, meta = _coerce_layers(chain)
    if isinstance(chain, Mapping) and "color_space" not in meta and "color_space" in chain:
        meta["color_space"] = chain["color_space"]

    safe_layers = []
    recovered = []
    dropped = []
    for i, item in enumerate(layers):
        layer = _layer_from_item(item, i)
        name = layer.get("filter")
        if name not in FILTER_LIMITS:
            dropped.append(layer.get("id"))
            continue
        low, high = FILTER_LIMITS[name]
        strength = _as_float(layer.get("strength"), 0.0)
        clamped = max(low, min(high, strength))
        if abs(clamped - strength) > 1e-9:
            recovered.append({"layer": layer.get("id"), "from": strength, "to": clamped})
            layer["strength"] = round(clamped, 6)
        safe_layers.append(layer)

    built = _chain_from_layers(safe_layers, meta)
    built["fallback"] = True
    built["recovered"] = recovered
    built["dropped"] = dropped
    built["reason"] = None if error is None else str(error)
    return built


def determinism_filterchain(chain: Any = None, repeats: int = 2) -> bool:
    """重复渲染同一条链，确认管线、签名与色彩空间完全一致。"""
    chain_spec = chain
    count = max(2, _as_int(repeats, 2))
    baseline = None
    for _ in range(count):
        result = render_filterchain(chain_spec, target="export")
        fingerprint = (
            result["pipeline_id"],
            result["signature"],
            result["color_space"],
            result["stage_count"],
        )
        if baseline is None:
            baseline = fingerprint
        elif fingerprint != baseline:
            return False
    return True


def replay_filterchain(chain: Any = None, journal: Any = None) -> dict:
    """按操作日志回放滤镜链，返回回放后的规范化链。

    日志动作：``add``/``append``、``remove``/``undo``、``update``。
    """
    if journal is None and isinstance(chain, Mapping):
        journal = chain.get("journal")

    built = build_filterchain(chain)
    layers = [copy.deepcopy(layer) for layer in built["layers"]]
    applied = 0

    if isinstance(journal, Sequence) and not isinstance(journal, (str, bytes)):
        for action in journal:
            if isinstance(action, str):
                action = {"action": action}
            if not isinstance(action, Mapping):
                continue
            kind = str(action.get("action", action.get("op", ""))).lower()
            if kind in ("add", "append", "push"):
                item = action.get("layer", action.get("value"))
                if item is not None:
                    layers.append(copy.deepcopy(item))
                    applied += 1
            elif kind in ("remove", "undo", "pop"):
                ref = action.get("index", action.get("id", action.get("layer")))
                # 未指定目标时与 pfc_layer_undo 保持一致：撤销栈顶。
                target = len(layers) - 1 if ref is None else _lookup_layer(layers, ref)
                if target >= 0:
                    layers.pop(target)
                    applied += 1
            elif kind in ("update", "set"):
                ref = action.get("index", action.get("id", action.get("layer")))
                target = _lookup_layer(layers, ref)
                patch = action.get("patch", action.get("value", {}))
                if target >= 0:
                    if isinstance(patch, Mapping):
                        layers[target].update(copy.deepcopy(dict(patch)))
                    applied += 1
            else:
                continue

    replayed = _chain_from_layers(layers, {"color_space": built["color_space"]})
    replayed["replayed"] = applied
    replayed["signature"] = _digest(_stages(replayed["layers"], replayed["color_space"]))
    return replayed
