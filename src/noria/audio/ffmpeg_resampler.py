"""Small LGPL FFmpeg resampler adapter used by the Windows audio pipeline."""

from __future__ import annotations

import ctypes as C
from functools import lru_cache
from pathlib import Path

import numpy as np


class _ChannelLayout(C.Structure):
    _fields_ = [
        ("order", C.c_int),
        ("nb_channels", C.c_int),
        ("mask_or_map", C.c_uint64),
        ("opaque", C.c_void_p),
    ]


def _function(library, name: str, argtypes: list, restype):
    function = getattr(library, name)
    function.argtypes = argtypes
    function.restype = restype
    return function


@lru_cache(maxsize=2)
def _libraries(directory: Path):
    # Resolve dependencies in the app-local DLL directory and System32.
    # Windows can reuse a loaded dependency by basename before searching.
    kernel = C.WinDLL("kernel32", use_last_error=True)
    get_module = _function(kernel, "GetModuleHandleW", [C.c_wchar_p], C.c_void_p)
    get_path = _function(kernel, "GetModuleFileNameW", [C.c_void_p, C.c_wchar_p, C.c_uint], C.c_uint)
    paths = [directory / name for name in ("avutil-61.dll", "swresample-7.dll")]
    for path in paths:
        handle = get_module(path.name)
        if handle:
            buffer = C.create_unicode_buffer(32768)
            size = get_path(handle, buffer, len(buffer))
            if not 0 < size < len(buffer) or Path(buffer.value).resolve() != path:
                raise OSError(f"Conflicting loaded DLL: {path.name}")
    return tuple(C.CDLL(str(path), winmode=0x100 | 0x800) for path in paths)


class FFmpegResampler:
    """Convert mono signed 16-bit PCM to mono float32 at 16 kHz.

    The filter state is retained across calls. Call ``feed(None)`` to flush
    delayed samples, then ``close()``. DLLs are loaded only when an instance is
    created, keeping import-time audio diagnostics independent of FFmpeg.
    """

    output_rate = 16000

    def __init__(self, source_rate: int, library_dir: Path | None = None):
        if type(source_rate) is not int or not 0 < source_rate <= 384000:
            raise ValueError("Sample rate must be a positive integer at most 384000 Hz.")
        directory = Path(library_dir) if library_dir is not None else Path(__file__).with_name("native")
        directory = directory.resolve()
        try:
            self._util, self._swr = _libraries(directory)
        except (OSError, AttributeError) as exc:
            raise RuntimeError(f"Could not load the bundled LGPL resampler from {directory}") from exc

        layout_pointer = C.POINTER(_ChannelLayout)
        context_pointer = C.POINTER(C.c_void_p)
        data_pointer = C.POINTER(C.c_void_p)
        self._default_layout = _function(
            self._util, "av_channel_layout_default", [layout_pointer, C.c_int], None
        )
        get_format = _function(self._util, "av_get_sample_fmt", [C.c_char_p], C.c_int)
        alloc = _function(
            self._swr,
            "swr_alloc_set_opts2",
            [context_pointer, layout_pointer, C.c_int, C.c_int,
             layout_pointer, C.c_int, C.c_int, C.c_int, C.c_void_p],
            C.c_int,
        )
        init = _function(self._swr, "swr_init", [C.c_void_p], C.c_int)
        self._free = _function(self._swr, "swr_free", [context_pointer], None)
        self._get_output_samples = _function(
            self._swr, "swr_get_out_samples", [C.c_void_p, C.c_int], C.c_int
        )
        self._convert = _function(
            self._swr,
            "swr_convert",
            [C.c_void_p, data_pointer, C.c_int, data_pointer, C.c_int],
            C.c_int,
        )

        mono = _ChannelLayout()
        self._default_layout(C.byref(mono), 1)
        self._context = C.c_void_p()
        try:
            self._check(alloc(
                C.byref(self._context), C.byref(mono), get_format(b"fltp"), self.output_rate,
                C.byref(mono), get_format(b"s16"), source_rate, 0, None,
            ))
            self._check(init(self._context))
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _check(result: int) -> int:
        if result < 0:
            raise RuntimeError(f"libswresample error {result}")
        return result

    def feed(self, pcm: bytes | bytearray | memoryview | None) -> np.ndarray:
        """Return newly available float32 samples; pass None once to flush."""
        if getattr(self, "_context", None) is None or not self._context.value:
            raise RuntimeError("The FFmpeg resampler is closed.")
        if pcm is None:
            source_pointer, source_count = None, 0
            source = None
        else:
            if len(pcm) % 2:
                raise ValueError("int16 PCM must contain complete two-byte samples.")
            source = np.frombuffer(pcm, dtype=np.int16)
            if not source.size:
                return np.empty(0, dtype=np.float32)
            source_pointer = (C.c_void_p * 1)(source.ctypes.data)
            source_count = int(source.size)

        capacity = self._check(self._get_output_samples(self._context, source_count))
        output = np.empty(capacity, dtype=np.float32)
        output_pointer = (C.c_void_p * 1)(output.ctypes.data)
        produced = self._check(self._convert(
            self._context, output_pointer, capacity, source_pointer, source_count
        ))
        return output[:produced]

    def close(self) -> None:
        context = getattr(self, "_context", None)
        if context is not None and context.value:
            free = getattr(self, "_free", None)
            if free is not None:
                free(C.byref(self._context))
        self._context = None

    def __enter__(self) -> FFmpegResampler:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def __del__(self):
        self.close()
