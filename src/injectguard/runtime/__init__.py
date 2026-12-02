"""Runtime security guards for InjectGuard (Canary, Egress, Spotlight)."""

from injectguard.runtime.canary import CanaryInjectionResult, CanaryManager
from injectguard.runtime.egress import EgressGuard, EgressVerificationResult
from injectguard.runtime.spotlight import SpotlightGuard, SpotlightMode, SpotlightResult

__all__ = [
    "CanaryManager",
    "CanaryInjectionResult",
    "EgressGuard",
    "EgressVerificationResult",
    "SpotlightGuard",
    "SpotlightMode",
    "SpotlightResult",
]
