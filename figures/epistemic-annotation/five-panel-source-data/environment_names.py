"""Display names in manuscript order. Trial records keep their original IDs."""

ENVIRONMENTS = {
    "spectra_elucidation": "Spectroscopic Structure Elucidation",
    "wetlab": "Inorganic Qualitative Analysis",
    "resistor_network": "Circuit Inference",
    "psychometrics": "Psychometric Modeling",
    "retrosynthesis": "Retrosynthetic Planning",
    "inference_opt": "Inference-Time Optimization",
    "corral_md": "Molecular Simulation",
    "stargazer": "Planetary Orbit Inference",
    "afm": "AFM Experiment Execution",
}


def table_headings(environments):
    """Fit full names over narrow numeric columns without shortening them."""
    headings = []
    for env in environments:
        name = ENVIRONMENTS[env]
        # Balance at a word boundary and keep hyphenated words intact.
        split = min(
            (i for i, c in enumerate(name) if c == " "),
            key=lambda i: abs(2 * i - len(name)),
        )
        lines = name[:split] + r"\\" + name[split + 1 :]
        headings.append(rf"\rotatebox{{90}}{{\shortstack[l]{{{lines}}}}}")
    return headings
