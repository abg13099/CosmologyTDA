# Lazy so that light submodules (caching, progress) don't pull in healpix/matplotlib.
def __getattr__(name):
    if name == "plot_healpix_mollweide":
        from .plotting import plot_healpix_mollweide
        return plot_healpix_mollweide
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
