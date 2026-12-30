"""Modular per-domain neutral observers for Corral Bayesian support quantification."""

from .afm import AfmObserver
from .bic import BicObserver
from .corral_md import CorralMdObserver
from .generic import GenericDomainObserver
from .inference_opt import InferenceOptObserver
from .registry import SUPPORTED_DOMAINS, detect_domain, get_domain_observer
from .resistor import ResistorObserver, solve_equivalent_resistance
from .retrosynthesis import RetrosynthesisObserver
from .samplemath import SampleMathObserver
from .spectra import SpectraObserver
from .wetlab import DEFAULT_WETLAB_CATIONS, WetLabObserver

__all__ = [
    "DEFAULT_WETLAB_CATIONS",
    "SUPPORTED_DOMAINS",
    "AfmObserver",
    "BicObserver",
    "CorralMdObserver",
    "GenericDomainObserver",
    "InferenceOptObserver",
    "ResistorObserver",
    "RetrosynthesisObserver",
    "SampleMathObserver",
    "SpectraObserver",
    "WetLabObserver",
    "detect_domain",
    "get_domain_observer",
    "solve_equivalent_resistance",
]
