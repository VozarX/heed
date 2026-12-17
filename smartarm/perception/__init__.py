from .detectors import Detector, SimSegmentationDetector
from .discovery import Candidate, TableDiscovery
from .fixtures import FixtureRegistry
from .locator import PerceptionLocator
from .openvocab import OpenVocabDetector

__all__ = ["Candidate", "TableDiscovery", "FixtureRegistry", "Detector", "SimSegmentationDetector", "PerceptionLocator", "OpenVocabDetector"]
