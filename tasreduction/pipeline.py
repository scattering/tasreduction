from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

from .combination import add_scans, subtract_scans
from .dataset import TripleAxisScan


@dataclass
class ReducePipeline:
    signals: List[TripleAxisScan] = field(default_factory=list)
    empties: List[TripleAxisScan] = field(default_factory=list)
    intermediates: List[TripleAxisScan] = field(default_factory=list)
    combined: List[TripleAxisScan] = field(default_factory=list)

    def add_signal(self, scan: TripleAxisScan):
        self.signals.append(scan)

    def add_empty(self, scan: TripleAxisScan):
        self.empties.append(scan)

    def sum_signals(self, indices: Optional[Sequence[int]] = None) -> TripleAxisScan:
        collection = self._select(self.signals, indices)
        merged = add_scans(collection)
        merged.record_treatment("Signals summed")
        self.intermediates.append(merged)
        return merged

    def sum_empties(self, indices: Optional[Sequence[int]] = None) -> TripleAxisScan:
        collection = self._select(self.empties, indices)
        merged = add_scans(collection)
        merged.record_treatment("Empties summed")
        self.intermediates.append(merged)
        return merged

    def subtract_background(self, signal: TripleAxisScan, background: TripleAxisScan) -> TripleAxisScan:
        result = subtract_scans(signal, background)
        self.intermediates.append(result)
        return result

    def zip_data(self, scans: Sequence[TripleAxisScan], axis=None) -> TripleAxisScan:
        base = scans[0].clone()
        for scan in scans[1:]:
            base = base.merge(scan)
        base.record_treatment("Zipped scans")
        self.intermediates.append(base)
        return base

    def finalize(self, scan: TripleAxisScan):
        self.combined.append(scan)

    @staticmethod
    def _select(scans: List[TripleAxisScan], indices: Optional[Sequence[int]]) -> List[TripleAxisScan]:
        if indices is None:
            return scans
        return [scans[i] for i in indices]


__all__ = ["ReducePipeline"]
