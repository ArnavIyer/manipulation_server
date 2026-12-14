#!/usr/bin/env python3
"""Shared TCP wire protocol for Mac Mini Policy Server <-> Jetson Rollout Client.

Uses stdlib + numpy only (no pickle, no torch, no lerobot) so it stays
compatible across Python 3.12 / NumPy 2.x (Mac) and Python 3.10 / NumPy 1.x
(Jetson).

Wire framing:
    [4-byte uint32 big-endian frame_len] + frame
where:
    frame = [4-byte uint32 big-endian header_len] + header_json_utf8 + binary_payload
"""

from __future__ import annotations

import json
import socket
import struct
from typing import Any

import numpy as np

IMAGE_SHAPE: tuple[int, int, int] = (200, 320, 3)
STATE_SHAPE: tuple[int] = (7,)
ACTION_SHAPE: tuple[int, int] = (8, 7)

IMAGE_NBYTES: int = IMAGE_SHAPE[0] * IMAGE_SHAPE[1] * IMAGE_SHAPE[2]  # 192_000
STATE_NBYTES: int = STATE_SHAPE[0] * 4  # 28
OBS_PAYLOAD_NBYTES: int = IMAGE_NBYTES + IMAGE_NBYTES + STATE_NBYTES  # 384_028
ACTION_NBYTES: int = ACTION_SHAPE[0] * ACTION_SHAPE[1] * 4  # 224

MAX_FRAME_BYTES: int = 16 * 1024 * 1024  # 16 MiB guard

VALID_COMMANDS: frozenset[str] = frozenset({"PING", "RESET", "OBSERVE", "PREDICT"})

_LEN_STRUCT = struct.Struct("!I")
_TWO_LEN_STRUCT = struct.Struct("!II")
_WIRE_FLOAT32 = np.dtype("<f4")
_WIRE_UINT8 = np.dtype("uint8")


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    """Read exactly ``n`` bytes from ``sock``, raising ConnectionError on EOF."""
    if n == 0:
        return b""
    buf = bytearray(n)
    view = memoryview(buf)
    received = 0
    while received < n:
        chunk_len = sock.recv_into(view[received:])
        if chunk_len == 0:
            if received == 0:
                raise EOFError("Peer closed connection cleanly before next message")
            raise ConnectionError(
                f"Peer closed connection mid-message ({received}/{n} bytes received)"
            )
        received += chunk_len
    return bytes(buf)


def send_message(sock: socket.socket, header: dict[str, Any], payload: bytes = b"") -> None:
    """Serialize ``header`` as UTF-8 JSON and send a framed message over ``sock``."""
    if not isinstance(header, dict):
        raise TypeError(f"header must be a dict, got {type(header).__name__}")
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise TypeError(f"payload must be bytes-like, got {type(payload).__name__}")

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    header_len = len(header_bytes)
    payload_bytes = bytes(payload) if not isinstance(payload, bytes) else payload
    frame_len = _LEN_STRUCT.size + header_len + len(payload_bytes)

    if frame_len > MAX_FRAME_BYTES:
        raise ValueError(
            f"Outgoing frame size {frame_len} exceeds MAX_FRAME_BYTES ({MAX_FRAME_BYTES})"
        )

    packet = _TWO_LEN_STRUCT.pack(frame_len, header_len) + header_bytes + payload_bytes
    sock.sendall(packet)


def recv_message(sock: socket.socket) -> tuple[dict[str, Any], bytes]:
    """Receive one framed message from ``sock`` and return ``(header, payload)``."""
    frame_len_bytes = _recv_exact(sock, _LEN_STRUCT.size)
    (frame_len,) = _LEN_STRUCT.unpack(frame_len_bytes)

    if frame_len < _LEN_STRUCT.size or frame_len > MAX_FRAME_BYTES:
        raise ValueError(
            f"Invalid frame_len={frame_len} (allowed [{_LEN_STRUCT.size}, {MAX_FRAME_BYTES}])"
        )

    frame = _recv_exact(sock, frame_len)
    (header_len,) = _LEN_STRUCT.unpack_from(frame, 0)
    max_header_len = frame_len - _LEN_STRUCT.size
    if header_len == 0 or header_len > max_header_len:
        raise ValueError(
            f"Invalid header_len={header_len} for frame_len={frame_len}"
        )

    header_raw = frame[_LEN_STRUCT.size : _LEN_STRUCT.size + header_len]
    try:
        header = json.loads(header_raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Malformed JSON header: {exc}") from exc

    if not isinstance(header, dict):
        raise ValueError(f"Decoded header must be a JSON object, got {type(header).__name__}")

    payload = frame[_LEN_STRUCT.size + header_len :]
    return header, payload


def _validate_array(
    arr: np.ndarray,
    expected_shape: tuple[int, ...],
    expected_dtype: np.dtype,
    name: str,
) -> np.ndarray:
    if not isinstance(arr, np.ndarray):
        raise TypeError(f"{name} must be a numpy.ndarray, got {type(arr).__name__}")
    if arr.shape != expected_shape:
        raise ValueError(f"{name} must have shape {expected_shape}, got {arr.shape}")
    if arr.dtype != expected_dtype:
        raise ValueError(f"{name} must have dtype {expected_dtype}, got {arr.dtype}")
    return np.ascontiguousarray(arr)


def pack_observation(
    context_rgb: np.ndarray,
    wrist_rgb: np.ndarray,
    state: np.ndarray,
    *,
    cmd: str = "PREDICT",
    step: int | None = None,
) -> tuple[dict[str, Any], bytes]:
    """Validate and pack an observation into ``(header, payload)`` without pickle."""
    ctx = _validate_array(context_rgb, IMAGE_SHAPE, _WIRE_UINT8, "context_rgb")
    wrist = _validate_array(wrist_rgb, IMAGE_SHAPE, _WIRE_UINT8, "wrist_rgb")
    st = _validate_array(state, STATE_SHAPE, np.dtype(np.float32), "state")
    st_wire = np.ascontiguousarray(st.astype(_WIRE_FLOAT32, copy=False))

    header: dict[str, Any] = {
        "cmd": cmd,
        "context_shape": list(IMAGE_SHAPE),
        "context_dtype": "uint8",
        "wrist_shape": list(IMAGE_SHAPE),
        "wrist_dtype": "uint8",
        "state_shape": list(STATE_SHAPE),
        "state_dtype": "float32",
    }
    if step is not None:
        header["step"] = int(step)

    payload = ctx.tobytes(order="C") + wrist.tobytes(order="C") + st_wire.tobytes(order="C")
    return header, payload


def unpack_observation(
    header: dict[str, Any], payload: bytes
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate and unpack ``(header, payload)`` into ``(context_rgb, wrist_rgb, state)``."""
    if not isinstance(header, dict):
        raise TypeError(f"header must be a dict, got {type(header).__name__}")
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise TypeError(f"payload must be bytes-like, got {type(payload).__name__}")

    if "context_shape" in header and list(header["context_shape"]) != list(IMAGE_SHAPE):
        raise ValueError(
            f"context_shape mismatch: expected {list(IMAGE_SHAPE)}, got {header['context_shape']}"
        )
    if "context_dtype" in header and header["context_dtype"] != "uint8":
        raise ValueError(
            f"context_dtype mismatch: expected 'uint8', got {header['context_dtype']!r}"
        )
    if "wrist_shape" in header and list(header["wrist_shape"]) != list(IMAGE_SHAPE):
        raise ValueError(
            f"wrist_shape mismatch: expected {list(IMAGE_SHAPE)}, got {header['wrist_shape']}"
        )
    if "wrist_dtype" in header and header["wrist_dtype"] != "uint8":
        raise ValueError(
            f"wrist_dtype mismatch: expected 'uint8', got {header['wrist_dtype']!r}"
        )
    if "state_shape" in header and list(header["state_shape"]) != list(STATE_SHAPE):
        raise ValueError(
            f"state_shape mismatch: expected {list(STATE_SHAPE)}, got {header['state_shape']}"
        )
    if "state_dtype" in header and header["state_dtype"] != "float32":
        raise ValueError(
            f"state_dtype mismatch: expected 'float32', got {header['state_dtype']!r}"
        )

    if len(payload) != OBS_PAYLOAD_NBYTES:
        raise ValueError(
            f"Observation payload length mismatch: expected {OBS_PAYLOAD_NBYTES} bytes, got {len(payload)}"
        )

    mv = memoryview(payload)
    offset = 0
    ctx_buf = mv[offset : offset + IMAGE_NBYTES]
    offset += IMAGE_NBYTES
    wrist_buf = mv[offset : offset + IMAGE_NBYTES]
    offset += IMAGE_NBYTES
    state_buf = mv[offset : offset + STATE_NBYTES]

    context_rgb = np.frombuffer(ctx_buf, dtype=_WIRE_UINT8).reshape(IMAGE_SHAPE).copy()
    wrist_rgb = np.frombuffer(wrist_buf, dtype=_WIRE_UINT8).reshape(IMAGE_SHAPE).copy()
    state = (
        np.frombuffer(state_buf, dtype=_WIRE_FLOAT32)
        .reshape(STATE_SHAPE)
        .astype(np.float32, copy=True)
    )

    if not context_rgb.flags["C_CONTIGUOUS"]:
        raise ValueError("Unpacked context_rgb is not C-contiguous")
    if not wrist_rgb.flags["C_CONTIGUOUS"]:
        raise ValueError("Unpacked wrist_rgb is not C-contiguous")
    if not state.flags["C_CONTIGUOUS"]:
        raise ValueError("Unpacked state is not C-contiguous")

    return context_rgb, wrist_rgb, state


def pack_actions(actions: np.ndarray) -> bytes:
    """Validate ``(8, 7)`` float32 actions and serialize to raw little-endian bytes."""
    act = _validate_array(actions, ACTION_SHAPE, np.dtype(np.float32), "actions")
    act_wire = np.ascontiguousarray(act.astype(_WIRE_FLOAT32, copy=False))
    return act_wire.tobytes(order="C")


def unpack_actions(payload: bytes) -> np.ndarray:
    """Deserialize raw bytes into a writable C-contiguous ``(8, 7)`` float32 array."""
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise TypeError(f"payload must be bytes-like, got {type(payload).__name__}")
    if len(payload) != ACTION_NBYTES:
        raise ValueError(
            f"Actions payload length mismatch: expected {ACTION_NBYTES} bytes, got {len(payload)}"
        )
    actions = (
        np.frombuffer(payload, dtype=_WIRE_FLOAT32)
        .reshape(ACTION_SHAPE)
        .astype(np.float32, copy=True)
    )
    if not actions.flags["C_CONTIGUOUS"]:
        raise ValueError("Unpacked actions array is not C-contiguous")
    return actions
