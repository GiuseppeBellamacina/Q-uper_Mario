"""Monkey-patches for nes_py / gym compatibility with modern NumPy."""
import numpy as np


def apply_all():
    """Apply all compatibility patches. Safe to call multiple times."""
    _patch_numpy_compat()
    _patch_rom_overflow()
    _patch_ram_overflow()


def _patch_numpy_compat():
    if not hasattr(np, "bool8"):
        np.bool8 = np.bool_


def _patch_rom_overflow():
    import nes_py._rom

    _ROM = nes_py._rom.ROM
    if getattr(_ROM, "_patched_int", False):
        return
    for attr in list(vars(_ROM)):
        prop = getattr(_ROM, attr, None)
        if isinstance(prop, property):
            fget = prop.fget

            def _make(fn):
                def _get(self):
                    val = fn(self)
                    return int(val) if isinstance(val, (int, float, np.integer)) else val
                return _get

            setattr(_ROM, attr, property(_make(fget)))
    _ROM._patched_int = True


def _patch_ram_overflow():
    import nes_py.nes_env

    _NESEnv = nes_py.nes_env.NESEnv
    if getattr(_NESEnv, "_patched_ram", False):
        return

    class _SafeRAM(np.ndarray):
        def __getitem__(self, key):
            val = super().__getitem__(key)
            return int(val) if isinstance(val, np.integer) else val

    orig = _NESEnv._ram_buffer

    def _patched(self):
        return orig(self).view(_SafeRAM)

    _NESEnv._ram_buffer = _patched
    _NESEnv._patched_ram = True
