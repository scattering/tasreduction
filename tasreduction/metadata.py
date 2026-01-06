"""Metadata helpers for triple-axis scans."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Mapping, Optional


_DISTINCT_FIELDS = {
    "Signal",
    "Reference",
    "FixedE",
    "Lattice",
    "Orient",
    "MonoSpacing",
    "AnaSpacing",
    "MonoVertiFocus",
    "MonoHorizFocus",
    "AnalyzerDetectorMode",
    "AnalyzerFocusMode",
    "FilterTranslation",
    "RadialCollimator",
    "SollerCollimator",
    "ScanVariable",
    "CountType",
    "DesiredDetector",
}


@dataclass
class MetaTag:
    name: str
    value: Any
    distinct: bool = False


@dataclass
class TripleAxisMetadata:
    tags: Dict[str, MetaTag] = field(default_factory=dict)

    def set(self, name: str, value: Any, *, distinct: Optional[bool] = None):
        if value is None:
            return
        if distinct is None:
            distinct = name in _DISTINCT_FIELDS
        self.tags[name] = MetaTag(name=name, value=value, distinct=distinct)

    def update(self, mapping: Mapping[str, Any], *, distinct_keys: Optional[Iterable[str]] = None):
        distinct_set = set(distinct_keys or ())
        for key, value in mapping.items():
            if value is None:
                continue
            self.set(key, value, distinct=key in distinct_set)

    def get(self, name: str, default=None):
        tag = self.tags.get(name)
        return default if tag is None else tag.value

    def as_dict(self) -> Dict[str, Any]:
        return {name: tag.value for name, tag in self.tags.items()}

    def compatible_with(self, other: "TripleAxisMetadata") -> bool:
        for name, tag in self.tags.items():
            if not tag.distinct:
                continue
            other_tag = other.tags.get(name)
            if other_tag is None or other_tag.value is None or tag.value is None:
                continue
            if other_tag.value != tag.value:
                return False
        return True

    @classmethod
    def from_mapping(
        cls,
        mapping: Mapping[str, Any],
        *,
        distinct_overrides: Optional[Iterable[str]] = None,
    ) -> "TripleAxisMetadata":
        meta = cls()
        meta.update(mapping, distinct_keys=distinct_overrides)
        return meta

    def merge_from(self, other: "TripleAxisMetadata"):
        for name, tag in other.tags.items():
            if name not in self.tags:
                self.tags[name] = tag


__all__ = ["TripleAxisMetadata", "MetaTag"]
