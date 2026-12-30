"""ONNX metadata helpers for sherpa-onnx model compatibility.

sherpa-onnx identifies speaker-embedding models through metadata records
stored in the ONNX ``ModelProto.metadata_props`` field. Checkpoints exported
with a bare ``torch.onnx.export`` (for example the CAMPPlus model hosted at
``welcomyou/campplus-3dspeaker-200k-onnx``) carry no metadata at all and are
rejected by sherpa-onnx with ``No model_type in the metadata!``.

This module appends the missing metadata records to a downloaded model file
without re-serializing any of the original bytes: protobuf parsers merge
repeated occurrences of the ``metadata_props`` field (field number 14), so
appending records at the end of the file is a valid, lossless edit. The
operation is idempotent -- files that already carry ``model_type`` or
``framework`` metadata are left untouched.
"""

METADATA_FIELD_NUMBER = 14

# Metadata records the sherpa-onnx 3D-Speaker speaker-embedding
# implementation requires (speaker-embedding-extractor-model.cc reads
# output_dim, sample_rate, normalize_samples, language, and framework;
# feature_normalize_type is optional but part of the upstream metadata).
# ``framework=3d-speaker`` is the key sherpa-onnx uses to select its
# CAMPPlus implementation. The values match the default
# welcomyou/campplus-3dspeaker-200k-onnx model (192-dim, zh+en).
SHERPA_EMBEDDING_METADATA = (
    ("framework", "3d-speaker"),
    ("language", "Chinese, English"),
    ("sample_rate", "16000"),
    ("output_dim", "192"),
    ("normalize_samples", "1"),
    ("feature_normalize_type", "global-mean"),
)


def _read_varint(buf, pos):
    """Decode a protobuf varint from ``buf``; return ``(value, next_pos)``."""
    result = 0
    shift = 0
    while True:
        if pos >= len(buf):
            raise ValueError("truncated varint")
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return result, pos
        shift += 7
        if shift > 63:
            raise ValueError("varint too long")


def _varint(value):
    """Encode a non-negative integer as a protobuf varint."""
    if value < 0:
        raise ValueError("varints are non-negative")
    out = bytearray()
    while True:
        bits = value & 0x7F
        value >>= 7
        if value:
            out.append(bits | 0x80)
        else:
            out.append(bits)
            return bytes(out)


def _iter_fields(buf):
    """Yield ``(field_number, payload)`` for length-delimited fields.

    Walks the protobuf wire format of ``buf`` at the top level. Only
    length-delimited (wire type 2) fields yield a payload; scalar fields
    are skipped. Raises ``ValueError`` on malformed input.
    """
    pos = 0
    end = len(buf)
    while pos < end:
        tag, pos = _read_varint(buf, pos)
        field, wire = tag >> 3, tag & 0x07
        if field == 0:
            raise ValueError("invalid field number 0")
        if wire == 0:
            _, pos = _read_varint(buf, pos)
        elif wire == 1:
            pos += 8
        elif wire == 2:
            length, pos = _read_varint(buf, pos)
            if pos + length > end:
                raise ValueError("truncated field")
            yield field, buf[pos:pos + length]
            pos += length
        elif wire == 5:
            pos += 4
        else:
            raise ValueError("unsupported wire type: %d" % wire)
        if pos > end:
            raise ValueError("truncated field")


def _string_entry(key, value):
    """Encode one ``StringStringEntryProto`` metadata record."""
    key_bytes = key.encode("utf-8")
    value_bytes = value.encode("utf-8")
    return (
        bytes((0x0A,)) + _varint(len(key_bytes)) + key_bytes
        + bytes((0x12,)) + _varint(len(value_bytes)) + value_bytes
    )


def _metadata_from_bytes(data):
    """Parse the ``metadata_props`` map out of raw ModelProto bytes."""
    metadata = {}
    for field, payload in _iter_fields(data):
        if field != METADATA_FIELD_NUMBER:
            continue
        key = ""
        value = ""
        for entry_field, entry_payload in _iter_fields(payload):
            if entry_field == 1:
                key = entry_payload.decode("utf-8", "replace")
            elif entry_field == 2:
                value = entry_payload.decode("utf-8", "replace")
        metadata[key] = value
    return metadata


def read_metadata(path):
    """Return the ONNX ModelProto metadata map of ``path`` as a dict.

    Raises ``OSError`` when the file cannot be read and ``ValueError``
    when the bytes are not well-formed protobuf.
    """
    with open(path, "rb") as handle:
        data = handle.read()
    return _metadata_from_bytes(data)


def append_metadata(path, entries):
    """Append ``(key, value)`` metadata records to the ONNX file.

    Appending field-14 records at the end of the file is valid protobuf:
    parsers merge repeated ``metadata_props`` entries. Existing bytes are
    never rewritten.
    """
    records = bytearray()
    for key, value in entries:
        entry = _string_entry(str(key), str(value))
        records += bytes((0x72,))  # field 14 (metadata_props), wire type 2
        records += _varint(len(entry))
        records += entry
    with open(path, "ab") as handle:
        handle.write(bytes(records))


def ensure_sherpa_embedding_metadata(path):
    """Make a raw speaker-embedding ONNX export loadable by sherpa-onnx.

    Appends the sherpa-onnx CAMPPlus metadata records (see
    ``SHERPA_EMBEDDING_METADATA``) when the file lacks model
    identification metadata entirely. Returns ``True`` when records were
    appended and ``False`` when the file already identifies itself
    (``model_type`` or ``framework`` metadata present), when nothing was
    missing, or when the file could not be read or parsed. Never raises
    for unreadable files; diarization then fails with sherpa-onnx's own
    actionable error message instead.
    """
    if not path:
        return False
    try:
        with open(path, "rb") as handle:
            data = handle.read()
        existing = _metadata_from_bytes(data)
    except (OSError, ValueError):
        return False
    if "model_type" in existing or "framework" in existing:
        return False
    missing = [
        (key, value)
        for key, value in SHERPA_EMBEDDING_METADATA
        if key not in existing
    ]
    if not missing:
        return False
    try:
        append_metadata(path, missing)
    except OSError:
        return False
    return True
