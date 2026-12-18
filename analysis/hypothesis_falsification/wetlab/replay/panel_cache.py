"""Optional per-process memoization of identical WetLab calculations during replay."""

from functools import lru_cache

from .wet_replay import init_worker


def init_cached_worker():
    from wetlab import colors, engine

    init_worker()
    colors._hex_to_lab = lru_cache(maxsize=8192)(colors._hex_to_lab)
    spectrum = colors.absorption_spectrum

    @lru_cache(maxsize=8192)
    def by_components(vector):
        return spectrum(dict(zip(colors.SPECTRA, vector, strict=True)))

    def absorption(composition):
        return by_components(
            tuple(composition.get(k, 0) for k in colors.SPECTRA)
        ).copy()

    colors.absorption_spectrum = absorption
    # The spectrum is the only composition-dependent input of solution_color.
    solution_color = engine.solution_color

    @lru_cache(maxsize=8192)
    def colour(vector):
        return solution_color(dict(zip(colors.SPECTRA, vector, strict=True)))

    engine.solution_color = lambda composition: colour(
        tuple(composition.get(k, 0) for k in colors.SPECTRA)
    )
    solve = engine.Solution.equilibrate

    def equilibrate(obj, *args, **kwargs):
        if args or kwargs:
            return solve(obj, *args, **kwargs)
        # Reuse solved states only within the very same engine, for the exact
        # species vector, temperature, pressure, volume and default tolerances.
        cache = vars(obj._engine).setdefault("_panel_solves", {})
        key = (
            obj.volume,
            float(obj.state.temperature()),
            float(obj.state.pressure()),
            tuple(map(float, obj.state.speciesAmounts())),
        )
        if key in cache:
            previous = cache[key]
            new = previous.clone()
            new.description = obj.description
            new._eq_iters = previous._eq_iters
            new._eq_error = previous._eq_error
            vars(obj).update(vars(new))
            return None
        solve(obj)
        previous = obj.clone()
        previous._eq_iters = obj._eq_iters
        previous._eq_error = obj._eq_error
        cache[key] = previous
        return None

    engine.Solution.equilibrate = equilibrate
