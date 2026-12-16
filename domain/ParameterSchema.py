# domain/ParameterSchema.py
from typing import Any, Optional
from domain.ParameterSpec import ParameterSpec


DEFAULT_TELEMETRY_PARAMETERS: dict[str, dict[str, Any]] = {
    "is_stopped": {
        "default": False, "type": bool, "emit_on_change": True,
        "reset_on_camera_switch": True, "include_in_kafka": True,
        "include_in_csv": True, "details_label": "Parado",
        "positive_from": "stopped_seconds",
    },
    "stopped_seconds": {
        "default": 0.0, "type": float, "round_digits": 3,
        "csv_format": "{:.3f}", "reset_on_camera_switch": True,
        "include_in_kafka": True, "include_in_csv": True,
    },
}

DEFAULT_CSV_BASE_FIELDS: tuple[str, ...] = (
    "event_index", "event_type", "global_id", "camera_id", "origin_camera", "next_camera",
    "ambiente_id", "merged_cameras", "cameras_path", "people_in_camera", "object_class",
    "confidence_pct", "reid_similarity_pct", "timestamp_in", "timestamp_out",
    "datetime_in", "datetime_out", "duration_seconds", "reid_distance", "details",
)


class ParameterSchema:
    """Centralized schema driving TrackContext, Behaviors, GlobalIdentityManager, CSV, and Kafka."""

    def __init__(
        self,
        specs: dict[str, ParameterSpec],
        disabled_names: frozenset[str],
        csv_base_fields: tuple[str, ...],
        kafka_excluded: frozenset[str],
        kafka_included: Optional[frozenset[str]],
    ):
        self.specs = specs
        self.disabled_names = disabled_names
        self.csv_base_fields = csv_base_fields
        self.kafka_excluded = kafka_excluded
        self.kafka_included = kafka_included

    @classmethod
    def from_config(cls, config=None) -> "ParameterSchema":
        raw_params = getattr(config, "TELEMETRY_PARAMETERS", None)
        if raw_params is None:
            raw_params = DEFAULT_TELEMETRY_PARAMETERS
        specs, disabled = {}, set()
        for name, cfg in raw_params.items():
            spec = cfg if isinstance(cfg, ParameterSpec) else ParameterSpec.from_dict(name, cfg)
            if spec.enabled:
                specs[name] = spec
            else:
                disabled.add(name)
        csv_base = tuple(getattr(config, "CSV_BASE_FIELDS", DEFAULT_CSV_BASE_FIELDS))
        k_excl = frozenset(getattr(config, "KAFKA_EXCLUDED_FIELDS", ()) or ())
        k_incl_raw = getattr(config, "KAFKA_INCLUDED_FIELDS", None)
        k_incl = frozenset(k_incl_raw) if k_incl_raw is not None else None
        return cls(specs, frozenset(disabled), csv_base, k_excl, k_incl)

    @property
    def enabled_names(self) -> tuple[str, ...]:
        return tuple(self.specs.keys())

    @property
    def emit_on_change_names(self) -> tuple[str, ...]:
        return tuple(name for name, spec in self.specs.items() if spec.emit_on_change)

    def default_reset_values(self) -> dict[str, Any]:
        return {name: spec.default for name, spec in self.specs.items() if spec.reset_on_camera_switch}

    def filter_params(self, raw_params: Optional[dict[str, Any]]) -> dict[str, Any]:
        if not raw_params:
            return {}
        return {
            name: self.specs[name].coerce(val)
            for name, val in raw_params.items()
            if name in self.specs
        }

    def resolve_all(
        self, *sources: Optional[dict[str, Any]], compute_ctx: Optional[dict[str, Any]] = None
    ) -> dict[str, Any]:
        resolved: dict[str, Any] = {}
        ctx = dict(compute_ctx) if isinstance(compute_ctx, dict) else {}
        for name, spec in self.specs.items():
            val = spec.resolve(*sources, resolved, compute_ctx=ctx)
            resolved[name] = val
            ctx[name] = val
        return resolved

    def apply_to_row(self, row: dict[str, Any], *sources: Optional[dict[str, Any]]) -> dict[str, Any]:
        for name in self.disabled_names:
            row.pop(name, None)
        resolved = self.resolve_all(*sources, row, compute_ctx=row)
        row.update(resolved)
        return row

    def format_for_record(self, record: dict[str, Any]) -> dict[str, Any]:
        return {
            name: spec.format_csv(record.get(name, spec.default))
            for name, spec in self.specs.items()
        }

    def format_details_suffix(self, data: dict[str, Any]) -> str:
        parts = [
            f"{spec.details_label}={data.get(name, spec.default)}"
            for name, spec in self.specs.items()
            if spec.details_label
        ]
        return (" | " + " | ".join(parts)) if parts else ""

    def get_csv_fields(self) -> list[str]:
        fields = [f for f in self.csv_base_fields if f not in self.disabled_names]
        extras = [name for name, spec in self.specs.items() if spec.include_in_csv and name not in fields]
        if extras and fields and fields[-1] == "details":
            return [*fields[:-1], *extras, "details"]
        return [*fields, *extras]

    def project_kafka_payload(self, record: dict[str, Any]) -> dict[str, Any]:
        blocked = self.disabled_names | self.kafka_excluded | {
            name for name, spec in self.specs.items() if not spec.include_in_kafka
        }
        return {
            k: v for k, v in record.items()
            if k not in blocked and (self.kafka_included is None or k in self.kafka_included)
        }
