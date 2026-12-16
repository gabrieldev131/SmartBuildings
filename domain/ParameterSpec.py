# domain/ParameterSpec.py
from dataclasses import dataclass
from typing import Any, Callable, Optional


@dataclass(slots=True)
class ParameterSpec:
    """Declarative specification for a single telemetry/export parameter."""

    name: str
    default: Any = None
    value_type: Any = None
    source: Optional[str] = None
    positive_from: Optional[str] = None
    compute: Optional[Callable[[dict[str, Any]], Any]] = None
    round_digits: Optional[int] = None
    csv_format: Optional[str] = None
    include_in_kafka: bool = True
    include_in_csv: bool = False
    emit_on_change: bool = False
    reset_on_camera_switch: bool = False
    details_label: Optional[str] = None
    enabled: bool = True

    @classmethod
    def from_dict(cls, name: str, raw: dict[str, Any]) -> "ParameterSpec":
        return cls(
            name=name,
            default=raw.get("default"),
            value_type=raw.get("type"),
            source=raw.get("source"),
            positive_from=raw.get("positive_from"),
            compute=raw.get("compute"),
            round_digits=raw.get("round_digits"),
            csv_format=raw.get("csv_format"),
            include_in_kafka=bool(raw.get("include_in_kafka", True)),
            include_in_csv=bool(raw.get("include_in_csv", False)),
            emit_on_change=bool(raw.get("emit_on_change", False)),
            reset_on_camera_switch=bool(raw.get("reset_on_camera_switch", False)),
            details_label=raw.get("details_label"),
            enabled=bool(raw.get("enabled", True)),
        )

    @staticmethod
    def _coerce_bool(value: Any) -> bool:
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "yes", "sim")
        return bool(value)

    def coerce(self, value: Any) -> Any:
        if value is None:
            return self.default
        try:
            casted = self._coerce_bool(value) if self.value_type is bool else (
                self.value_type(value) if self.value_type is not None else value
            )
        except (TypeError, ValueError):
            casted = self.default
        if self.round_digits is not None and isinstance(casted, (int, float)) and not isinstance(casted, bool):
            return round(casted, self.round_digits)
        return casted

    def format_csv(self, value: Any) -> Any:
        coerced = self.coerce(value)
        if self.csv_format and coerced is not None:
            try:
                return self.csv_format.format(coerced)
            except (TypeError, ValueError):
                return coerced
        return coerced

    @staticmethod
    def extract_path(data: Optional[dict[str, Any]], path: str) -> tuple[bool, Any]:
        if not isinstance(data, dict):
            return False, None
        curr: Any = data
        for part in path.split("."):
            if not isinstance(curr, dict) or part not in curr:
                return False, None
            curr = curr[part]
        return True, curr

    def _resolve_direct(self, sources: tuple[Optional[dict[str, Any]], ...]) -> tuple[bool, Any]:
        for src in sources:
            if isinstance(src, dict) and self.name in src and src[self.name] is not None:
                return True, src[self.name]
        return False, None

    def _resolve_derived(
        self, sources: tuple[Optional[dict[str, Any]], ...], compute_ctx: Optional[dict[str, Any]]
    ) -> tuple[bool, Any]:
        if self.source:
            for src in (*sources, compute_ctx):
                found, val = self.extract_path(src, self.source)
                if found and val is not None:
                    return True, val
        if self.compute is not None and isinstance(compute_ctx, dict):
            return True, self.compute(compute_ctx)
        if self.positive_from:
            for src in (*sources, compute_ctx):
                found, val = self.extract_path(src, self.positive_from)
                if found and val is not None:
                    return True, bool(float(val) > 0.0)
        return False, None

    def resolve(self, *sources: Optional[dict[str, Any]], compute_ctx: Optional[dict[str, Any]] = None) -> Any:
        found, val = self._resolve_direct(sources)
        if not found:
            found, val = self._resolve_derived(sources, compute_ctx)
        return self.coerce(val) if found else self.default
