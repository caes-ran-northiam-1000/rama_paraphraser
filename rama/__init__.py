__version__ = "2.0.0"

def __getattr__(name):
    if name == "RamaParaphraserSystem":
        from .pipeline import RamaParaphraserSystem
        return RamaParaphraserSystem
    raise AttributeError(name)

__all__ = ["RamaParaphraserSystem", "__version__"]
