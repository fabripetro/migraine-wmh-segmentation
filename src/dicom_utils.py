"""Pure-Python clinical DICOM (MR T2-FLAIR) discovery, selection, and 3D NIfTI reconstruction.

Designed for real hospital PACS exports (single or multi-sequence DICOM ``.zip`` archives
and multi-file ``.dcm`` slice drops) without requiring external OS binaries such as
``dcm2niix``. Uses ``pydicom`` automatically when installed, and falls back to an
embedded DICOM Part 10 Little-Endian parser so inference works out-of-the-box in any
minimal Python environment.

All reconstructed NIfTI volumes are converted from DICOM **LPS+** coordinates into
canonical **RAS+** orientation and stripped of patient-identifying header metadata.
"""

from __future__ import annotations

import hashlib
import io
import re
import struct
import uuid
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

try:  # Optional acceleration / compressed-syntax support if user installs pydicom
    import pydicom  # type: ignore
except ImportError:  # pragma: no cover - verified pure-Python path
    pydicom = None  # type: ignore


# DICOM Explicit VR types that encode a 2-byte reserved field + 4-byte uint32 length
_LONG_EXPLICIT_VRS = frozenset({
    b"OB", b"OD", b"OF", b"OL", b"OV", b"OW", b"SQ", b"SV", b"UC", b"UN", b"UR", b"UT", b"UV"
})
_TEXT_VRS = frozenset({
    "AE", "AS", "CS", "DA", "DS", "DT", "IS", "LO", "LT", "PN", "SH", "ST", "TM", "UI", "UR", "UT", "UC"
})

_COMPRESSED_TRANSFER_SYNTAXES = frozenset({
    "1.2.840.10008.1.2.4.50",
    "1.2.840.10008.1.2.4.51",
    "1.2.840.10008.1.2.4.57",
    "1.2.840.10008.1.2.4.70",
    "1.2.840.10008.1.2.4.80",
    "1.2.840.10008.1.2.4.81",
    "1.2.840.10008.1.2.4.90",
    "1.2.840.10008.1.2.4.91",
    "1.2.840.10008.1.2.5",
})

_FLAIR_POSITIVE_TOKENS = (
    "flair",
    "dark fluid",
    "fluid att",
    "darkfluid",
    "tirm",
)

_NON_FLAIR_NEGATIVE_TOKENS = frozenset({
    "localizer",
    "scout",
    "survey",
    "loc",
    "adc",
    "trace",
    "dwi",
    "diff",
    "b1000",
    "swi",
    "mip",
    "tof",
    "angio",
    "mprage",
    "bravo",
    "fspgr",
    "spgr",
    "3dt1",
    "t1",
    "t1w",
    "bold",
    "fmri",
    "dti",
    "perf",
    "asl",
    "mask",
    "seg",
    "prob",
    "secondary",
})


@dataclass
class DicomSlice:
    """Normalized metadata and 2D pixel array for one DICOM image slice."""

    source_name: str
    patient_id: str
    study_uid: str
    series_uid: str
    series_number: int
    series_description: str
    protocol_name: str
    sequence_name: str
    modality: str
    image_type: str
    instance_number: int
    rows: int
    cols: int
    image_position_patient: tuple[float, float, float]
    image_orientation_patient: tuple[float, float, float, float, float, float]
    pixel_spacing: tuple[float, float]  # (row_spacing_mm, col_spacing_mm)
    slice_thickness: float
    spacing_between_slices: float | None
    repetition_time: float | None
    echo_time: float | None
    inversion_time: float | None
    pixel_array: np.ndarray  # float32 (Rows, Columns) after RescaleSlope/Intercept


@dataclass
class ConvertedDicomSeries:
    """Anonymized 3D RAS+ NIfTI output reconstructed from an auto-selected DICOM series."""

    subject_id: str
    filename: str
    nifti_bytes: bytes
    series_uid: str
    series_description: str
    num_slices: int
    voxel_spacing_mm: tuple[float, float, float]
    selection_score: float
    selection_reason: str


def is_dicom_bytes(raw: bytes) -> bool:
    """Return True if raw bytes begin with a standard DICOM Part 10 ``DICM`` header."""
    return len(raw) > 132 and raw[128:132] == b"DICM"


def is_dicom_filename(filename: str) -> bool:
    """Return True if the filename carries an explicit DICOM extension."""
    lower = Path(filename).name.lower()
    return lower.endswith(".dcm") or lower.endswith(".dicom") or lower.endswith(".ima")


def _safe_float(val: Any, default: float | None = None) -> float | None:
    if val is None or val == "":
        return default
    try:
        return float(str(val).strip().split("\\")[0])
    except (ValueError, TypeError):
        return default


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None or val == "":
        return default
    try:
        return int(round(float(str(val).strip().split("\\")[0])))
    except (ValueError, TypeError):
        return default


def _safe_float_tuple(val: Any, expected_len: int, default: tuple[float, ...]) -> tuple[float, ...]:
    if val is None or val == "":
        return default
    if isinstance(val, (list, tuple)):
        parts = [ _safe_float(v) for v in val ]
    else:
        parts = [ _safe_float(v) for v in str(val).strip().split("\\") if v.strip() ]
    if len(parts) < expected_len or any(p is None for p in parts[:expected_len]):
        return default
    return tuple(float(p) for p in parts[:expected_len])  # type: ignore[arg-type]


def _sanitize_subject_id(raw: str, fallback: str = "dicom_scan") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", (raw or "").strip()).strip("._-")
    return cleaned[:64] if cleaned else fallback


def _skip_undefined_item(buf: memoryview, pos: int, explicit: bool, endian: str) -> int:
    """Advance ``pos`` past an undefined-length DICOM Sequence Item."""
    n = len(buf)
    while pos + 8 <= n:
        group, elem = struct.unpack_from(f"{endian}HH", buf, pos)
        pos += 4
        if group == 0xFFFE and elem == 0xE00D:
            pos += 4  # Item delimitation length (0x00000000)
            return pos
        if group == 0xFFFE and elem == 0xE0DD:
            pos += 4
            return pos
        if group == 0xFFFE and elem == 0xE000:
            (item_len,) = struct.unpack_from(f"{endian}I", buf, pos)
            pos += 4
            if item_len == 0xFFFFFFFF:
                pos = _skip_undefined_item(buf, pos, explicit, endian)
            else:
                pos += item_len
            continue

        if explicit:
            vr = bytes(buf[pos : pos + 2])
            pos += 2
            if vr in _LONG_EXPLICIT_VRS:
                pos += 2
                (length,) = struct.unpack_from(f"{endian}I", buf, pos)
                pos += 4
            else:
                (length,) = struct.unpack_from(f"{endian}H", buf, pos)
                pos += 2
            if length == 0xFFFFFFFF:
                if vr == b"SQ":
                    pos = _skip_undefined_sequence(buf, pos, explicit, endian)
                else:
                    return n
            else:
                pos += length
        else:
            (length,) = struct.unpack_from(f"{endian}I", buf, pos)
            pos += 4
            if length == 0xFFFFFFFF:
                pos = _skip_undefined_sequence(buf, pos, explicit, endian)
            else:
                pos += length
    return n


def _skip_undefined_sequence(buf: memoryview, pos: int, explicit: bool, endian: str) -> int:
    """Advance ``pos`` past an undefined-length DICOM Sequence (``SQ``)."""
    n = len(buf)
    while pos + 8 <= n:
        group, elem = struct.unpack_from(f"{endian}HH", buf, pos)
        pos += 4
        (length,) = struct.unpack_from(f"{endian}I", buf, pos)
        pos += 4
        if group == 0xFFFE and elem == 0xE0DD:
            return pos
        if group == 0xFFFE and elem == 0xE000:
            if length == 0xFFFFFFFF:
                pos = _skip_undefined_item(buf, pos, explicit, endian)
            else:
                pos += length
        elif length != 0xFFFFFFFF:
            pos += length
    return n


def _decode_tag_value(tag: tuple[int, int], vr: str | None, val_bytes: bytes, endian: str) -> Any:
    if tag in {(0x0028, 0x0010), (0x0028, 0x0011), (0x0028, 0x0100), (0x0028, 0x0101), (0x0028, 0x0102), (0x0028, 0x0103), (0x0028, 0x0002)}:
        if len(val_bytes) >= 2:
            return struct.unpack_from(f"{endian}H", val_bytes, 0)[0]
    if vr in {"US"} and len(val_bytes) >= 2:
        return struct.unpack_from(f"{endian}H", val_bytes, 0)[0]
    if vr in {"SS"} and len(val_bytes) >= 2:
        return struct.unpack_from(f"{endian}h", val_bytes, 0)[0]
    if vr in {"UL"} and len(val_bytes) >= 4:
        return struct.unpack_from(f"{endian}I", val_bytes, 0)[0]
    if vr in {"SL"} and len(val_bytes) >= 4:
        return struct.unpack_from(f"{endian}i", val_bytes, 0)[0]
    if vr in {"FL"} and len(val_bytes) >= 4:
        return struct.unpack_from(f"{endian}f", val_bytes, 0)[0]
    if vr in {"FD"} and len(val_bytes) >= 8:
        return struct.unpack_from(f"{endian}d", val_bytes, 0)[0]
    if vr in _TEXT_VRS or vr is None:
        return val_bytes.rstrip(b"\x00 ").decode("latin-1", errors="ignore").strip()
    return val_bytes


def _parse_dicom_pure_python(raw: bytes, source_name: str) -> DicomSlice | None:
    """Parse uncompressed DICOM Part 10 Little/Big-Endian slice without external deps."""
    if not is_dicom_bytes(raw):
        return None

    buf = memoryview(raw)
    n = len(buf)
    pos = 132

    tags_needed = {
        (0x0002, 0x0000),  # FileMetaInformationGroupLength
        (0x0002, 0x0010),  # TransferSyntaxUID
        (0x0008, 0x0008),  # ImageType
        (0x0008, 0x0060),  # Modality
        (0x0008, 0x103E),  # SeriesDescription
        (0x0010, 0x0020),  # PatientID
        (0x0018, 0x0024),  # SequenceName
        (0x0018, 0x0050),  # SliceThickness
        (0x0018, 0x0080),  # RepetitionTime
        (0x0018, 0x0081),  # EchoTime
        (0x0018, 0x0082),  # InversionTime
        (0x0018, 0x0088),  # SpacingBetweenSlices
        (0x0018, 0x1030),  # ProtocolName
        (0x0020, 0x000D),  # StudyInstanceUID
        (0x0020, 0x000E),  # SeriesInstanceUID
        (0x0020, 0x0011),  # SeriesNumber
        (0x0020, 0x0013),  # InstanceNumber
        (0x0020, 0x0032),  # ImagePositionPatient
        (0x0020, 0x0037),  # ImageOrientationPatient
        (0x0028, 0x0002),  # SamplesPerPixel
        (0x0028, 0x0010),  # Rows
        (0x0028, 0x0011),  # Columns
        (0x0028, 0x0030),  # PixelSpacing
        (0x0028, 0x0100),  # BitsAllocated
        (0x0028, 0x0101),  # BitsStored
        (0x0028, 0x0102),  # HighBit
        (0x0028, 0x0103),  # PixelRepresentation
        (0x0028, 0x1052),  # RescaleIntercept
        (0x0028, 0x1053),  # RescaleSlope
    }

    extracted: dict[tuple[int, int], Any] = {}
    pixel_bytes: bytes | None = None
    transfer_syntax = "1.2.840.10008.1.2.1"
    in_meta = True
    meta_end_pos: int | None = None

    while pos + 8 <= n:
        # Group 0002 File Meta Info is always Explicit VR Little Endian; once exited, never re-enter.
        if extracted.get((0x0002, 0x0010)):
            transfer_syntax = str(extracted[(0x0002, 0x0010)])

        if in_meta:
            if meta_end_pos is not None and pos >= meta_end_pos:
                in_meta = False
            else:
                group_peek, _ = struct.unpack_from("<HH", buf, pos)
                if group_peek != 0x0002:
                    in_meta = False

        if in_meta:
            endian = "<"
            explicit = True
        else:
            explicit = transfer_syntax != "1.2.840.10008.1.2"
            endian = ">" if transfer_syntax == "1.2.840.10008.1.2.2" else "<"

        group, elem = struct.unpack_from(f"{endian}HH", buf, pos)
        pos += 4
        tag = (group, elem)

        if group == 0xFFFE:
            (length,) = struct.unpack_from(f"{endian}I", buf, pos)
            pos += 4
            if length != 0xFFFFFFFF:
                pos += length
            continue

        vr_str: str | None = None
        if explicit:
            vr = bytes(buf[pos : pos + 2])
            vr_str = vr.decode("ascii", errors="ignore")
            pos += 2
            if vr in _LONG_EXPLICIT_VRS:
                if pos + 6 > n:
                    break
                pos += 2
                (length,) = struct.unpack_from(f"{endian}I", buf, pos)
                pos += 4
            else:
                if pos + 2 > n:
                    break
                (length,) = struct.unpack_from(f"{endian}H", buf, pos)
                pos += 2
        else:
            (length,) = struct.unpack_from(f"{endian}I", buf, pos)
            pos += 4

        if length == 0xFFFFFFFF:
            if tag == (0x7FE0, 0x0010):
                raise ValueError(
                    f"Compressed DICOM pixel data ({transfer_syntax}) in '{source_name}' requires "
                    "uncompressed export from PACS or pydicom with pixel decoders."
                )
            pos = _skip_undefined_sequence(buf, pos, explicit, endian)
            continue

        if pos + length > n:
            break

        if tag == (0x7FE0, 0x0010):
            pixel_bytes = bytes(buf[pos : pos + length])
            pos += length
            continue

        if tag in tags_needed:
            val_bytes = bytes(buf[pos : pos + length])
            extracted[tag] = _decode_tag_value(tag, vr_str, val_bytes, endian)
            if tag == (0x0002, 0x0000) and isinstance(extracted[tag], int):
                meta_end_pos = pos + length + int(extracted[tag])

        pos += length

    if transfer_syntax in _COMPRESSED_TRANSFER_SYNTAXES:
        raise ValueError(
            f"Compressed DICOM syntax ({transfer_syntax}) in '{source_name}' requires "
            "uncompressed DICOM or pydicom pixel decoder support."
        )

    rows = _safe_int(extracted.get((0x0028, 0x0010)), 0)
    cols = _safe_int(extracted.get((0x0028, 0x0011)), 0)
    if rows <= 0 or cols <= 0 or pixel_bytes is None:
        return None  # Non-image DICOM object (e.g., DICOMDIR, Structured Report)

    samples = _safe_int(extracted.get((0x0028, 0x0002)), 1)
    if samples != 1:
        return None  # Ignore RGB secondary-capture screenshots inside hospital archives

    bits_allocated = _safe_int(extracted.get((0x0028, 0x0100)), 16)
    bits_stored = _safe_int(extracted.get((0x0028, 0x0101)), bits_allocated)
    high_bit = _safe_int(extracted.get((0x0028, 0x0102)), bits_stored - 1)
    pixel_rep = _safe_int(extracted.get((0x0028, 0x0103)), 0)
    endian = ">" if transfer_syntax == "1.2.840.10008.1.2.2" else "<"

    if bits_allocated == 8:
        itemsize = 1
        dtype = np.dtype("int8" if pixel_rep == 1 else "uint8")
    elif bits_allocated == 16:
        itemsize = 2
        dtype = np.dtype(f"{endian}{'i2' if pixel_rep == 1 else 'u2'}")
    elif bits_allocated == 32:
        itemsize = 4
        dtype = np.dtype(f"{endian}{'i4' if pixel_rep == 1 else 'u4'}")
    else:
        raise ValueError(f"Unsupported DICOM BitsAllocated={bits_allocated} in '{source_name}'.")

    expected_bytes = rows * cols * itemsize
    if len(pixel_bytes) < expected_bytes:
        return None

    if 0 < bits_stored < bits_allocated:
        u_dtype = np.dtype("uint8" if itemsize == 1 else f"{endian}u{itemsize}")
        raw_u = np.frombuffer(pixel_bytes[:expected_bytes], dtype=u_dtype).reshape((rows, cols))
        shift = max(0, high_bit + 1 - bits_stored)
        mask = (1 << bits_stored) - 1
        vals = (raw_u >> shift) & mask
        if pixel_rep == 1:
            sign_bit = 1 << (bits_stored - 1)
            s_vals = vals.astype(np.int64)
            s_vals = np.where((s_vals & sign_bit) != 0, s_vals - (1 << bits_stored), s_vals)
            arr = s_vals.astype(np.float32)
        else:
            arr = vals.astype(np.float32)
    else:
        arr = np.frombuffer(pixel_bytes[:expected_bytes], dtype=dtype).reshape((rows, cols)).astype(np.float32)
    slope = _safe_float(extracted.get((0x0028, 0x1053)), 1.0) or 1.0
    intercept = _safe_float(extracted.get((0x0028, 0x1052)), 0.0) or 0.0
    if slope != 1.0 or intercept != 0.0:
        arr = arr * float(slope) + float(intercept)

    ipp = _safe_float_tuple(extracted.get((0x0020, 0x0032)), 3, (0.0, 0.0, 0.0))
    iop = _safe_float_tuple(extracted.get((0x0020, 0x0037)), 6, (1.0, 0.0, 0.0, 0.0, 1.0, 0.0))
    ps = _safe_float_tuple(extracted.get((0x0028, 0x0030)), 2, (1.0, 1.0))

    return DicomSlice(
        source_name=source_name,
        patient_id=str(extracted.get((0x0010, 0x0020)) or "").strip(),
        study_uid=str(extracted.get((0x0020, 0x000D)) or "study-1").strip(),
        series_uid=str(extracted.get((0x0020, 0x000E)) or "series-1").strip(),
        series_number=_safe_int(extracted.get((0x0020, 0x0011)), 0),
        series_description=str(extracted.get((0x0008, 0x103E)) or "").strip(),
        protocol_name=str(extracted.get((0x0018, 0x1030)) or "").strip(),
        sequence_name=str(extracted.get((0x0018, 0x0024)) or "").strip(),
        modality=str(extracted.get((0x0008, 0x0060)) or "MR").strip(),
        image_type=str(extracted.get((0x0008, 0x0008)) or "").strip(),
        instance_number=_safe_int(extracted.get((0x0020, 0x0013)), 0),
        rows=rows,
        cols=cols,
        image_position_patient=(float(ipp[0]), float(ipp[1]), float(ipp[2])),
        image_orientation_patient=(
            float(iop[0]), float(iop[1]), float(iop[2]),
            float(iop[3]), float(iop[4]), float(iop[5]),
        ),
        pixel_spacing=(float(ps[0]), float(ps[1])),
        slice_thickness=float(_safe_float(extracted.get((0x0018, 0x0050)), 1.0) or 1.0),
        spacing_between_slices=_safe_float(extracted.get((0x0018, 0x0088)), None),
        repetition_time=_safe_float(extracted.get((0x0018, 0x0080)), None),
        echo_time=_safe_float(extracted.get((0x0018, 0x0081)), None),
        inversion_time=_safe_float(extracted.get((0x0018, 0x0082)), None),
        pixel_array=arr,
    )


def parse_dicom_slice(raw: bytes, source_name: str = "slice.dcm") -> DicomSlice | None:
    """Parse one DICOM slice from bytes, returning ``None`` for non-image objects."""
    if len(raw) < 128 or raw[:2] == b"\x1f\x8b":
        return None

    has_part10 = is_dicom_bytes(raw)
    if pydicom is not None:  # pragma: no cover - used when pydicom is installed
        try:
            ds = pydicom.dcmread(io.BytesIO(raw), force=True)
            if not hasattr(ds, "PixelData") or not hasattr(ds, "Rows") or not hasattr(ds, "Columns"):
                return None
            if not (hasattr(ds, "SOPClassUID") or hasattr(ds, "Modality")):
                return None
            if int(getattr(ds, "SamplesPerPixel", 1)) != 1:
                return None
            arr = ds.pixel_array.astype(np.float32)
            if arr.ndim != 2:
                return None
            slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
            intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
            if slope != 1.0 or intercept != 0.0:
                arr = arr * slope + intercept
            ipp = _safe_float_tuple(getattr(ds, "ImagePositionPatient", None), 3, (0.0, 0.0, 0.0))
            iop = _safe_float_tuple(
                getattr(ds, "ImageOrientationPatient", None), 6, (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
            )
            ps = _safe_float_tuple(getattr(ds, "PixelSpacing", None), 2, (1.0, 1.0))
            img_type = getattr(ds, "ImageType", "")
            if isinstance(img_type, (list, tuple)):
                img_type = "\\".join(str(x) for x in img_type)
            return DicomSlice(
                source_name=source_name,
                patient_id=str(getattr(ds, "PatientID", "") or "").strip(),
                study_uid=str(getattr(ds, "StudyInstanceUID", "study-1") or "study-1").strip(),
                series_uid=str(getattr(ds, "SeriesInstanceUID", "series-1") or "series-1").strip(),
                series_number=_safe_int(getattr(ds, "SeriesNumber", 0), 0),
                series_description=str(getattr(ds, "SeriesDescription", "") or "").strip(),
                protocol_name=str(getattr(ds, "ProtocolName", "") or "").strip(),
                sequence_name=str(getattr(ds, "SequenceName", "") or "").strip(),
                modality=str(getattr(ds, "Modality", "MR") or "MR").strip(),
                image_type=str(img_type).strip(),
                instance_number=_safe_int(getattr(ds, "InstanceNumber", 0), 0),
                rows=int(ds.Rows),
                cols=int(ds.Columns),
                image_position_patient=(float(ipp[0]), float(ipp[1]), float(ipp[2])),
                image_orientation_patient=(
                    float(iop[0]), float(iop[1]), float(iop[2]),
                    float(iop[3]), float(iop[4]), float(iop[5]),
                ),
                pixel_spacing=(float(ps[0]), float(ps[1])),
                slice_thickness=float(_safe_float(getattr(ds, "SliceThickness", None), 1.0) or 1.0),
                spacing_between_slices=_safe_float(getattr(ds, "SpacingBetweenSlices", None), None),
                repetition_time=_safe_float(getattr(ds, "RepetitionTime", None), None),
                echo_time=_safe_float(getattr(ds, "EchoTime", None), None),
                inversion_time=_safe_float(getattr(ds, "InversionTime", None), None),
                pixel_array=arr,
            )
        except Exception:
            # Fall back to pure-Python parser if pydicom hits a quirk
            pass

    if not has_part10:
        return None
    return _parse_dicom_pure_python(raw, source_name=source_name)


def score_flair_series(series_slices: list[DicomSlice]) -> tuple[float, str]:
    """Score how likely a DICOM series is a T2-FLAIR brain MRI volume."""
    if not series_slices:
        return -1000.0, "empty"

    rep = series_slices[0]
    n_slices = len(series_slices)
    meta_text = " ".join([
        rep.series_description,
        rep.protocol_name,
        rep.sequence_name,
        rep.image_type,
    ]).lower()
    tok_list = [t for t in re.split(r"[^a-z0-9]+", meta_text) if t]
    tokens = set(tok_list)
    norm_text = " ".join(tok_list)

    score = 0.0
    reasons: list[str] = []

    if rep.modality and rep.modality.upper() != "MR":
        score -= 200.0
        reasons.append(f"non-MR({rep.modality})")

    if (
        any("flair" in t for t in tokens)
        or bool(tokens & {"tirm", "darkfluid"})
        or "dark fluid" in norm_text
        or "fluid att" in norm_text
    ):
        score += 100.0
        reasons.append("FLAIR keyword match")

    if bool(tokens & _NON_FLAIR_NEGATIVE_TOKENS) or "screen save" in norm_text:
        score -= 100.0
        reasons.append("non-FLAIR sequence keyword")

    if "derived" in tokens:
        score -= 15.0
        reasons.append("derived")

    # Physics-based heuristics (reliable even when descriptions are anonymized)
    ti = rep.inversion_time
    te = rep.echo_time
    tr = rep.repetition_time
    if ti is not None:
        if 1500.0 <= ti <= 3200.0:
            score += 60.0
            reasons.append(f"CSF-null TI={ti:.0f}ms")
        elif ti < 1200.0:
            score -= 40.0
            reasons.append(f"T1-like TI={ti:.0f}ms")

    if tr is not None and te is not None:
        if tr >= 4000.0 and te >= 75.0:
            score += 35.0
            reasons.append(f"long TR={tr:.0f}/TE={te:.0f}ms")
        elif tr < 2500.0 and te < 25.0:
            score -= 35.0
            reasons.append(f"T1-like TR={tr:.0f}/TE={te:.0f}ms")

    # Geometry completeness bonus
    if n_slices >= 12:
        score += 25.0
    elif n_slices < 5:
        score -= 120.0
        reasons.append(f"too few slices ({n_slices})")

    # Axial slightly preferred when both 2D axial and coronal/sagittal exist with same score
    if tokens & {"ax", "axi", "axial", "tra", "trans", "transverse"}:
        score += 5.0

    # Minor tie-breaker for larger volumetric slice counts
    score += min(n_slices, 250) * 0.05
    reason = ", ".join(reasons) if reasons else f"{n_slices} slices"
    return score, reason


def slices_to_nifti(series_slices: list[DicomSlice]) -> tuple[nib.Nifti1Image, tuple[float, float, float]]:
    """Reconstruct an anonymized canonical RAS+ ``Nifti1Image`` from 2D DICOM slices."""
    if len(series_slices) < 3:
        raise ValueError(
            f"At least 3 2D DICOM slices are required to build a 3D MRI volume (got {len(series_slices)})."
        )

    shapes = {(s.rows, s.cols) for s in series_slices}
    if len(shapes) != 1:
        raise ValueError(f"Mixed slice dimensions inside DICOM series: {sorted(shapes)}.")

    ref = series_slices[0]
    d_col = np.array(ref.image_orientation_patient[:3], dtype=np.float64)
    d_row = np.array(ref.image_orientation_patient[3:6], dtype=np.float64)
    if np.linalg.norm(d_col) < 1e-6 or np.linalg.norm(d_row) < 1e-6:
        d_col = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        d_row = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        d_col = d_col / np.linalg.norm(d_col)
        d_row = d_row / np.linalg.norm(d_row)

    slice_normal = np.cross(d_col, d_row)
    norm_len = float(np.linalg.norm(slice_normal))
    if norm_len < 1e-6:
        slice_normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        slice_normal = slice_normal / norm_len

    # Deduplicate overlapping instance slices keeping highest instance order if duplicated
    ordered = sorted(
        series_slices,
        key=lambda s: (
            float(np.dot(np.array(s.image_position_patient, dtype=np.float64), slice_normal)),
            s.instance_number,
            s.source_name,
        ),
    )

    positions = [np.array(s.image_position_patient, dtype=np.float64) for s in ordered]
    # Remove duplicate identical positions (common in secondary exports)
    deduped: list[DicomSlice] = []
    deduped_pos: list[np.ndarray] = []
    last_proj: float | None = None
    for slc, pos in zip(ordered, positions):
        proj = float(np.dot(pos, slice_normal))
        if last_proj is not None and abs(proj - last_proj) < 1e-4:
            continue
        deduped.append(slc)
        deduped_pos.append(pos)
        last_proj = proj

    if len(deduped) < 3:
        # Fallback to instance_number ordering if all IPP values were missing/identical
        deduped = sorted(series_slices, key=lambda s: (s.instance_number, s.source_name))
        step_mm = ref.spacing_between_slices or ref.slice_thickness or 1.0
        slice_step_vec = slice_normal * float(step_mm)
        first_pos = np.array(deduped[0].image_position_patient, dtype=np.float64)
    else:
        first_pos = deduped_pos[0]
        last_pos = deduped_pos[-1]
        slice_step_vec = (last_pos - first_pos) / float(len(deduped) - 1)
        if float(np.linalg.norm(slice_step_vec)) < 1e-5:
            step_mm = ref.spacing_between_slices or ref.slice_thickness or 1.0
            slice_step_vec = slice_normal * float(step_mm)

    # DICOM pixel matrix is (Rows, Columns); transpose each slice to NIfTI (Columns, Rows, Slices)
    vol = np.stack([s.pixel_array.T for s in deduped], axis=2).astype(np.float32)

    row_spacing, col_spacing = ref.pixel_spacing
    affine_lps = np.eye(4, dtype=np.float64)
    affine_lps[:3, 0] = d_col * float(col_spacing)
    affine_lps[:3, 1] = d_row * float(row_spacing)
    affine_lps[:3, 2] = slice_step_vec
    affine_lps[:3, 3] = first_pos

    # Convert DICOM LPS+ -> NIfTI RAS+ (negate X and Y)
    lps_to_ras = np.diag([-1.0, -1.0, 1.0, 1.0])
    affine_ras = lps_to_ras @ affine_lps

    nii = nib.Nifti1Image(vol, affine_ras)
    nii.header.set_xyzt_units("mm")
    # Strip any PHI from NIfTI header description
    nii.header["descrip"] = b"T2-FLAIR DICOM->RAS NIfTI (anonymized)"

    canonical = nib.as_closest_canonical(nii)
    # Copy clean data/affine to avoid lingering extensions
    clean_nii = nib.Nifti1Image(np.asarray(canonical.dataobj, dtype=np.float32), canonical.affine)
    clean_nii.header.set_xyzt_units("mm")
    clean_nii.header["descrip"] = b"T2-FLAIR DICOM->RAS NIfTI (anonymized)"
    zooms = tuple(float(z) for z in clean_nii.header.get_zooms()[:3])
    return clean_nii, (zooms[0], zooms[1], zooms[2])


def _nifti_to_gz_bytes(nii: nib.Nifti1Image) -> bytes:
    """Serialize a ``Nifti1Image`` cleanly into ``.nii.gz`` bytes in memory."""
    buf = io.BytesIO()
    gz_file = nib.FileHolder(fileobj=buf)
    nii.to_file_map({"header": gz_file, "image": gz_file})
    # Wrap raw uncompressed .nii into gzip when Nibabel writes to generic FileHolder
    raw_bytes = buf.getvalue()
    if raw_bytes[:2] == b"\x1f\x8b":
        return raw_bytes
    import gzip

    out = io.BytesIO()
    with gzip.GzipFile(fileobj=out, mode="wb", compresslevel=5) as gz:
        gz.write(raw_bytes)
    return out.getvalue()


def convert_dicom_blobs_to_nifti(
    named_blobs: list[tuple[str, bytes]],
    archive_label: str = "dicom_scan",
    *,
    anonymize_ids: bool = True,
) -> list[ConvertedDicomSeries]:
    """Group DICOM blobs by patient/study, auto-select T2-FLAIR per study, and build RAS+ NIfTI."""
    parsed: list[DicomSlice] = []
    decode_errors: list[str] = []

    for name, raw in named_blobs:
        if pydicom is None and not is_dicom_bytes(raw):
            continue
        try:
            slc = parse_dicom_slice(raw, source_name=name)
        except ValueError as exc:
            decode_errors.append(str(exc))
            continue
        if slc is not None:
            parsed.append(slc)

    if not parsed:
        if decode_errors:
            raise ValueError(decode_errors[0])
        raise ValueError("No valid 2D MR DICOM image slices found in the uploaded files.")

    # Group by (patient_id, study_uid) so multi-patient archives yield one subject per study
    studies: dict[tuple[str, str], list[DicomSlice]] = defaultdict(list)
    for slc in parsed:
        studies[(slc.patient_id, slc.study_uid)].append(slc)

    multi_study = len(studies) > 1
    results: list[ConvertedDicomSeries] = []
    base_fallback = _sanitize_subject_id(Path(archive_label).stem, fallback="dicom_scan")

    for idx, ((patient_id, _study_uid), study_slices) in enumerate(
        sorted(studies.items(), key=lambda kv: kv[0]), start=1
    ):
        series_map: dict[str, list[DicomSlice]] = defaultdict(list)
        for slc in study_slices:
            series_map[slc.series_uid].append(slc)

        # Rank all candidate series (prefer series with >= 3 slices)
        scored = []
        for s_uid, s_slices in series_map.items():
            sc, reason = score_flair_series(s_slices)
            scored.append((sc, reason, s_uid, s_slices))
        scored.sort(key=lambda item: item[0], reverse=True)

        reconstructed: tuple[float, str, str, list[DicomSlice], nib.Nifti1Image, tuple[float, float, float]] | None = None
        last_err: Exception | None = None
        for sc, reason, s_uid, s_slices in scored:
            if len(s_slices) < 3:
                continue
            try:
                nii, zooms = slices_to_nifti(s_slices)
                reconstructed = (sc, reason, s_uid, s_slices, nii, zooms)
                break
            except ValueError as exc:
                last_err = exc
                continue

        if reconstructed is None:
            if last_err is not None:
                raise ValueError(f"Failed to reconstruct 3D volume from selected FLAIR series: {last_err}") from last_err
            raise ValueError(
                "DICOM study does not contain any volumetric series with >= 3 slices."
            )

        best_score, best_reason, best_uid, best_slices, nii, zooms = reconstructed

        if anonymize_ids:
            digest = hashlib.sha256(f"{patient_id}|{_study_uid}".encode("utf-8")).hexdigest()[:8]
            subj = f"sub-{digest}"
        else:
            subj = _sanitize_subject_id(
                patient_id if patient_id else (f"{base_fallback}_{idx:02d}" if multi_study else base_fallback),
                fallback=f"{base_fallback}_{idx:02d}" if multi_study else base_fallback,
            )
        nifti_bytes = _nifti_to_gz_bytes(nii)
        results.append(
            ConvertedDicomSeries(
                subject_id=subj,
                filename=f"{subj}_FLAIR.nii.gz",
                nifti_bytes=nifti_bytes,
                series_uid=best_uid,
                series_description=best_slices[0].series_description or best_slices[0].protocol_name or "T2-FLAIR",
                num_slices=len(best_slices),
                voxel_spacing_mm=zooms,
                selection_score=round(float(best_score), 2),
                selection_reason=best_reason,
            )
        )

    return results


def extract_flair_nifti_from_zip(
    zip_bytes: bytes,
    archive_name: str = "exam.zip",
    *,
    anonymize_ids: bool = True,
    max_files: int = 4000,
    max_total_uncompressed_bytes: int = 1024 * 1024 * 1024,
    max_member_bytes: int = 128 * 1024 * 1024,
) -> list[ConvertedDicomSeries]:
    """Read a hospital DICOM ``.zip`` archive and return converted T2-FLAIR 3D NIfTI volumes."""
    blobs: list[tuple[str, bytes]] = []
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        file_count = 0
        total_uncompressed = 0
        for info in sorted(zf.infolist(), key=lambda x: x.filename):
            if info.is_dir():
                continue
            member_name = info.filename.replace("\\", "/")
            if "__MACOSX/" in member_name or Path(member_name).name.startswith("._"):
                continue
            if ".." in Path(member_name).parts:
                continue
            file_count += 1
            if file_count > max_files:
                raise ValueError(f"Archive '{archive_name}' exceeds maximum file limit ({max_files}).")
            if info.file_size > max_member_bytes:
                raise ValueError(
                    f"Archive member '{member_name}' exceeds maximum size ({max_member_bytes} bytes)."
                )
            if total_uncompressed + info.file_size > max_total_uncompressed_bytes:
                raise ValueError(
                    f"Archive '{archive_name}' exceeds maximum uncompressed size ({max_total_uncompressed_bytes} bytes)."
                )
            data = zf.read(info)
            if len(data) > max_member_bytes:
                raise ValueError(
                    f"Archive member '{member_name}' exceeds maximum size ({max_member_bytes} bytes)."
                )
            total_uncompressed += len(data)
            if total_uncompressed > max_total_uncompressed_bytes:
                raise ValueError(
                    f"Archive '{archive_name}' exceeds maximum uncompressed size ({max_total_uncompressed_bytes} bytes)."
                )
            if is_dicom_bytes(data) or (pydicom is not None and is_dicom_filename(member_name)):
                blobs.append((member_name, data))

    if not blobs:
        raise ValueError(f"Archive '{archive_name}' contains neither valid NIfTI files nor DICOM Part 10 slices.")

    return convert_dicom_blobs_to_nifti(blobs, archive_label=archive_name, anonymize_ids=anonymize_ids)


# ---------------------------------------------------------------------------
# Pure-Python DICOM Part 10 writer (for clinical round-trip & interoperability)
# ---------------------------------------------------------------------------


def _pack_explicit_element(group: int, elem: int, vr: bytes, value: bytes) -> bytes:
    """Encode a single Explicit VR Little Endian DICOM element padded to even length."""
    if len(value) % 2 == 1:
        pad = b"\x00" if (vr == b"UI" or vr in _LONG_EXPLICIT_VRS) else b" "
        value = value + pad

    header = struct.pack("<HH", group, elem) + vr
    if vr in _LONG_EXPLICIT_VRS:
        header += struct.pack("<HI", 0, len(value))
    else:
        header += struct.pack("<H", len(value))
    return header + value


def build_dicom_slice_bytes(
    pixel_data_2d: np.ndarray,
    *,
    patient_id: str,
    study_uid: str,
    series_uid: str,
    series_number: int,
    series_description: str,
    sequence_name: str,
    instance_number: int,
    ipp_lps: tuple[float, float, float],
    iop_lps: tuple[float, float, float, float, float, float],
    pixel_spacing_rc: tuple[float, float],
    slice_thickness: float,
    repetition_time: float,
    echo_time: float,
    inversion_time: float | None,
    rescale_slope: float,
    rescale_intercept: float,
    signed_16bit: bool,
) -> bytes:
    """Serialize one 2D image matrix into an uncompressed Explicit VR Little Endian DICOM file."""
    sop_class_uid = b"1.2.840.10008.5.1.4.1.1.4"  # MR Image Storage
    sop_instance_uid = f"1.2.826.0.1.3680043.8.498.{uuid.uuid4().int % 10**18}".encode("ascii")
    ts_uid = b"1.2.840.10008.1.2.1"

    meta_elems = b"".join([
        _pack_explicit_element(0x0002, 0x0001, b"OB", b"\x00\x01"),
        _pack_explicit_element(0x0002, 0x0002, b"UI", sop_class_uid),
        _pack_explicit_element(0x0002, 0x0003, b"UI", sop_instance_uid),
        _pack_explicit_element(0x0002, 0x0010, b"UI", ts_uid),
        _pack_explicit_element(0x0002, 0x0012, b"UI", b"1.2.826.0.1.3680043.8.498.1"),
    ])
    meta_group_len = _pack_explicit_element(0x0002, 0x0000, b"UL", struct.pack("<I", len(meta_elems)))

    rows, cols = pixel_data_2d.shape
    ds_parts = [
        _pack_explicit_element(0x0008, 0x0008, b"CS", b"ORIGINAL\\PRIMARY\\M\\NONE"),
        _pack_explicit_element(0x0008, 0x0016, b"UI", sop_class_uid),
        _pack_explicit_element(0x0008, 0x0018, b"UI", sop_instance_uid),
        _pack_explicit_element(0x0008, 0x0060, b"CS", b"MR"),
        _pack_explicit_element(0x0008, 0x103E, b"LO", series_description.encode("ascii", errors="ignore")),
        _pack_explicit_element(0x0010, 0x0020, b"LO", patient_id.encode("ascii", errors="ignore")),
        _pack_explicit_element(0x0018, 0x0024, b"SH", sequence_name.encode("ascii", errors="ignore")),
        _pack_explicit_element(0x0018, 0x0050, b"DS", f"{slice_thickness:.6f}".encode("ascii")),
        _pack_explicit_element(0x0018, 0x0080, b"DS", f"{repetition_time:.2f}".encode("ascii")),
        _pack_explicit_element(0x0018, 0x0081, b"DS", f"{echo_time:.2f}".encode("ascii")),
    ]
    if inversion_time is not None:
        ds_parts.append(_pack_explicit_element(0x0018, 0x0082, b"DS", f"{inversion_time:.2f}".encode("ascii")))

    ipp_str = "\\".join(f"{v:.6f}" for v in ipp_lps).encode("ascii")
    iop_str = "\\".join(f"{v:.6f}" for v in iop_lps).encode("ascii")
    ps_str = "\\".join(f"{v:.6f}" for v in pixel_spacing_rc).encode("ascii")

    ds_parts.extend([
        _pack_explicit_element(0x0020, 0x000D, b"UI", study_uid.encode("ascii")),
        _pack_explicit_element(0x0020, 0x000E, b"UI", series_uid.encode("ascii")),
        _pack_explicit_element(0x0020, 0x0011, b"IS", str(series_number).encode("ascii")),
        _pack_explicit_element(0x0020, 0x0013, b"IS", str(instance_number).encode("ascii")),
        _pack_explicit_element(0x0020, 0x0032, b"DS", ipp_str),
        _pack_explicit_element(0x0020, 0x0037, b"DS", iop_str),
        _pack_explicit_element(0x0028, 0x0002, b"US", struct.pack("<H", 1)),
        _pack_explicit_element(0x0028, 0x0004, b"CS", b"MONOCHROME2"),
        _pack_explicit_element(0x0028, 0x0010, b"US", struct.pack("<H", rows)),
        _pack_explicit_element(0x0028, 0x0011, b"US", struct.pack("<H", cols)),
        _pack_explicit_element(0x0028, 0x0030, b"DS", ps_str),
        _pack_explicit_element(0x0028, 0x0100, b"US", struct.pack("<H", 16)),
        _pack_explicit_element(0x0028, 0x0101, b"US", struct.pack("<H", 16)),
        _pack_explicit_element(0x0028, 0x0102, b"US", struct.pack("<H", 15)),
        _pack_explicit_element(0x0028, 0x0103, b"US", struct.pack("<H", 1 if signed_16bit else 0)),
        _pack_explicit_element(0x0028, 0x1052, b"DS", f"{rescale_intercept:.8f}".encode("ascii")),
        _pack_explicit_element(0x0028, 0x1053, b"DS", f"{rescale_slope:.8e}".encode("ascii")),
        _pack_explicit_element(0x7FE0, 0x0010, b"OW", pixel_data_2d.astype("<i2" if signed_16bit else "<u2").tobytes()),
    ])

    return (b"\x00" * 128) + b"DICM" + meta_group_len + meta_elems + b"".join(ds_parts)


def nifti_to_dicom_zip_bytes(
    nii_path: str | Path,
    *,
    patient_id: str = "ANON_CLINICAL",
    include_decoy_t1: bool = False,
) -> bytes:
    """Convert a 3D NIfTI volume into a clinical DICOM Part 10 ``.zip`` (optionally with a T1 decoy)."""
    nii = nib.as_closest_canonical(nib.load(str(nii_path)))
    data = np.asarray(nii.get_fdata(), dtype=np.float32)
    affine_ras = nii.affine.astype(np.float64)
    nx, ny, nz = data.shape

    col_vec_ras = affine_ras[:3, 0]
    row_vec_ras = affine_ras[:3, 1]
    col_spacing = float(np.linalg.norm(col_vec_ras))
    row_spacing = float(np.linalg.norm(row_vec_ras))
    slice_step_ras = affine_ras[:3, 2]
    slice_thickness = float(np.linalg.norm(slice_step_ras))

    d_col_ras = col_vec_ras / (col_spacing or 1.0)
    d_row_ras = row_vec_ras / (row_spacing or 1.0)
    d_col_lps = (-float(d_col_ras[0]), -float(d_col_ras[1]), float(d_col_ras[2]))
    d_row_lps = (-float(d_row_ras[0]), -float(d_row_ras[1]), float(d_row_ras[2]))
    iop_lps = d_col_lps + d_row_lps

    vmin = float(np.min(data))
    vmax = float(np.max(data))
    if vmin >= 0.0:
        signed_16bit = False
        intercept = 0.0
        slope = (vmax / 65000.0) if vmax > 0 else 1.0
        q_vol = np.clip(np.round((data - intercept) / slope), 0, 65000).astype("<u2")
    else:
        signed_16bit = True
        intercept = vmin
        span = max(vmax - vmin, 1e-6)
        slope = span / 65534.0
        q_vol = np.clip(np.round((data - intercept) / slope) - 32767.0, -32767, 32767).astype("<i2")
        # Adjust intercept for zero-centered int16 storage
        intercept = vmin + 32767.0 * slope

    study_uid = f"1.2.826.0.1.3680043.8.498.{uuid.uuid4().int % 10**16}"
    flair_series_uid = f"{study_uid}.2"

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for k in range(nz):
            pos_ras = affine_ras @ np.array([0.0, 0.0, float(k), 1.0], dtype=np.float64)
            ipp_lps = (-float(pos_ras[0]), -float(pos_ras[1]), float(pos_ras[2]))
            dcm_bytes = build_dicom_slice_bytes(
                q_vol[:, :, k].T,
                patient_id=patient_id,
                study_uid=study_uid,
                series_uid=flair_series_uid,
                series_number=2,
                series_description="AX_T2_FLAIR_FS",
                sequence_name="*tir2d1_19",
                instance_number=k + 1,
                ipp_lps=ipp_lps,
                iop_lps=iop_lps,
                pixel_spacing_rc=(row_spacing, col_spacing),
                slice_thickness=slice_thickness,
                repetition_time=9000.0,
                echo_time=92.0,
                inversion_time=2500.0,
                rescale_slope=slope,
                rescale_intercept=intercept,
                signed_16bit=signed_16bit,
            )
            zf.writestr(f"DICOM/SER002_FLAIR/IM_{k + 1:04d}.dcm", dcm_bytes)

        if include_decoy_t1:
            t1_series_uid = f"{study_uid}.1"
            for k in range(min(nz, 16)):
                pos_ras = affine_ras @ np.array([0.0, 0.0, float(k), 1.0], dtype=np.float64)
                ipp_lps = (-float(pos_ras[0]), -float(pos_ras[1]), float(pos_ras[2]))
                decoy_slice = (q_vol[:, :, k].T // 2)
                dcm_bytes = build_dicom_slice_bytes(
                    decoy_slice,
                    patient_id=patient_id,
                    study_uid=study_uid,
                    series_uid=t1_series_uid,
                    series_number=1,
                    series_description="SAG_T1_MPRAGE_PRE",
                    sequence_name="*tfl3d1_16",
                    instance_number=k + 1,
                    ipp_lps=ipp_lps,
                    iop_lps=iop_lps,
                    pixel_spacing_rc=(row_spacing, col_spacing),
                    slice_thickness=slice_thickness,
                    repetition_time=2300.0,
                    echo_time=2.98,
                    inversion_time=900.0,
                    rescale_slope=slope,
                    rescale_intercept=intercept,
                    signed_16bit=signed_16bit,
                )
                zf.writestr(f"DICOM/SER001_T1/IM_{k + 1:04d}.dcm", dcm_bytes)

    return buf.getvalue()
