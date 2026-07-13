"""
vehicle_composition.py
Dataclass bridging YOLO vehicle counts into the scenario classifier.
Keeps vehicle-type logic separate from the classifier thresholds.
"""
from dataclasses import dataclass
from typing import Dict


@dataclass
class VehicleComposition:
    car: int = 0
    bike: int = 0
    auto: int = 0
    bus: int = 0
    truck: int = 0

    @property
    def total(self) -> int:
        return self.car + self.bike + self.auto + self.bus + self.truck

    @property
    def truck_ratio(self) -> float:
        return self.truck / max(self.total, 1)

    @property
    def heavy_ratio(self) -> float:
        return (self.bus + self.truck) / max(self.total, 1)

    @property
    def bike_ratio(self) -> float:
        return self.bike / max(self.total, 1)

    @classmethod
    def from_dict(cls, counts: Dict[str, int]) -> "VehicleComposition":
        return cls(
            car=int(counts.get("Car", 0)),
            bike=int(counts.get("Bike", 0)),
            auto=int(counts.get("Auto", 0)),
            bus=int(counts.get("Bus", 0)),
            truck=int(counts.get("Truck", 0)),
        )

    def composition_tag(self) -> str:
        """Human-readable dominant vehicle type label."""
        if self.truck_ratio > 0.15:
            return f"truck-heavy ({self.truck_ratio:.0%} trucks)"
        if self.heavy_ratio > 0.25:
            return f"heavy-vehicle-heavy ({self.heavy_ratio:.0%} buses+trucks)"
        if self.bike_ratio > 0.60:
            return f"bike-dominant ({self.bike_ratio:.0%} bikes)"
        return f"mixed ({self.total} total)"
