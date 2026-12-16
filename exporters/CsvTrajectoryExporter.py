# exporters/CsvTrajectoryExporter.py
import csv
import logging
from typing import Optional
from domain.ParameterSchema import ParameterSchema
from exporters.ExporterRegistry import ExporterRegistry
from interfaces.IDataExporter import IDataExporter


@ExporterRegistry.register("csv")
class CsvTrajectoryExporter(IDataExporter):
    """Concrete `IDataExporter` that writes consolidated tracking records to a CSV file (SRP)."""

    def __init__(self, filename: str = "tracking_data_final.csv", fieldnames: Optional[list[str]] = None):
        self.filename = filename
        self.fieldnames = list(fieldnames) if fieldnames is not None else ParameterSchema.from_config(None).get_csv_fields()

    @classmethod
    def from_config(cls, config) -> "CsvTrajectoryExporter":
        schema = ParameterSchema.from_config(config)
        return cls(
            filename=getattr(config, "EXPORT_CSV_FILENAME", "tracking_data_final.csv"),
            fieldnames=schema.get_csv_fields(),
        )

    def export(self, records: list[dict]) -> None:
        if not records:
            return
        with open(self.filename, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(records)
        logging.info(f"[CsvTrajectoryExporter] Exportados {len(records)} registos para '{self.filename}'.")
