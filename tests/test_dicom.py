"""Unit tests for pure-Python DICOM parser, FLAIR selection, anonymization, and ZIP limits."""

from __future__ import annotations

import copy
import struct
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np

from src.dicom_utils import (
    DicomSlice,
    _pack_explicit_element,
    convert_dicom_blobs_to_nifti,
    extract_flair_nifti_from_zip,
    nifti_to_dicom_zip_bytes,
    parse_dicom_slice,
    score_flair_series,
)
from tests._helpers import make_synthetic_flair_nifti


def _build_dicom_bytes(
    *,
    rows: int = 16,
    cols: int = 16,
    pixel_arr: np.ndarray,
    series_uid: str = "1.2.3.4.5",
    series_desc: str = "AX_T2_FLAIR",
    instance_num: int = 1,
    z_pos: float = 0.0,
    bits_allocated: int = 16,
    bits_stored: int = 16,
    high_bit: int = 15,
    pixel_rep: int = 0,
    big_endian: bool = False,
    include_group_0200: bool = False,
) -> bytes:
    ts_uid = b"1.2.840.10008.1.2.2" if big_endian else b"1.2.840.10008.1.2.1"
    meta_elems = b"".join([
        _pack_explicit_element(0x0002, 0x0001, b"OB", b"\x00\x01"),
        _pack_explicit_element(0x0002, 0x0002, b"UI", b"1.2.840.10008.5.1.4.1.1.4"),
        _pack_explicit_element(0x0002, 0x0003, b"UI", f"1.2.826.0.1.3680043.8.498.{instance_num}".encode()),
        _pack_explicit_element(0x0002, 0x0010, b"UI", ts_uid),
    ])
    meta_group_len = _pack_explicit_element(0x0002, 0x0000, b"UL", struct.pack("<I", len(meta_elems)))

    endian = ">" if big_endian else "<"

    def pack_ds(group: int, elem: int, vr: bytes, value: bytes) -> bytes:
        if len(value) % 2 == 1:
            value = value + (b"\x00" if vr in {b"UI", b"OB", b"OW"} else b" ")
        hdr = struct.pack(f"{endian}HH", group, elem) + vr
        if vr in {b"OB", b"OW", b"SQ", b"UN"}:
            hdr += struct.pack(f"{endian}HI", 0, len(value))
        else:
            hdr += struct.pack(f"{endian}H", len(value))
        return hdr + value

    parts = []
    if include_group_0200:
        # In Big-Endian, group 0x0200 starts with bytes 02 00 -> 0x0002 if read as LE.
        parts.append(pack_ds(0x0200, 0x0010, b"LO", b"BIG_ENDIAN_TEST"))
    parts.extend([
        pack_ds(0x0008, 0x0060, b"CS", b"MR"),
        pack_ds(0x0008, 0x103E, b"LO", series_desc.encode()),
        pack_ds(0x0010, 0x0020, b"LO", b"RAW_PHI_ID"),
        pack_ds(0x0020, 0x000D, b"UI", b"1.2.3.4"),
        pack_ds(0x0020, 0x000E, b"UI", series_uid.encode()),
        pack_ds(0x0020, 0x0013, b"IS", str(instance_num).encode()),
        pack_ds(0x0020, 0x0032, b"DS", f"0\\0\\{z_pos:.2f}".encode()),
        pack_ds(0x0020, 0x0037, b"DS", b"1\\0\\0\\0\\1\\0"),
        pack_ds(0x0028, 0x0002, b"US", struct.pack(f"{endian}H", 1)),
        pack_ds(0x0028, 0x0010, b"US", struct.pack(f"{endian}H", rows)),
        pack_ds(0x0028, 0x0011, b"US", struct.pack(f"{endian}H", cols)),
        pack_ds(0x0028, 0x0030, b"DS", b"1.0\\1.0"),
        pack_ds(0x0028, 0x0100, b"US", struct.pack(f"{endian}H", bits_allocated)),
        pack_ds(0x0028, 0x0101, b"US", struct.pack(f"{endian}H", bits_stored)),
        pack_ds(0x0028, 0x0102, b"US", struct.pack(f"{endian}H", high_bit)),
        pack_ds(0x0028, 0x0103, b"US", struct.pack(f"{endian}H", pixel_rep)),
        pack_ds(0x7FE0, 0x0010, b"OW", pixel_arr.astype(f"{endian}u2").tobytes()),
    ])
    return (b"\x00" * 128) + b"DICM" + meta_group_len + meta_elems + b"".join(parts)


class DicomTests(unittest.TestCase):
    def test_roundtrip_anonymization_and_decoy_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            nii_path = make_synthetic_flair_nifti(Path(td) / "flair.nii.gz", lps=True)
            zbytes = nifti_to_dicom_zip_bytes(
                nii_path, patient_id="SECRET_MRN_99999", include_decoy_t1=True
            )
            converted = extract_flair_nifti_from_zip(zbytes, archive_name="hospital_exam.zip")
            self.assertEqual(len(converted), 1)
            item = converted[0]
            self.assertNotIn("SECRET_MRN_99999", item.subject_id)
            self.assertNotIn("SECRET_MRN_99999", item.filename)
            self.assertTrue(item.subject_id.startswith("sub-"))
            self.assertIn("FLAIR", item.series_description)

            rec_path = Path(td) / "rec.nii.gz"
            rec_path.write_bytes(item.nifti_bytes)
            nii_rec = nib.load(str(rec_path))
            self.assertEqual(nib.aff2axcodes(nii_rec.affine), ("R", "A", "S"))

            unmasked = extract_flair_nifti_from_zip(zbytes, anonymize_ids=False)
            self.assertEqual(unmasked[0].subject_id, "SECRET_MRN_99999")

            with self.assertRaises(ValueError):
                extract_flair_nifti_from_zip(zbytes, max_files=2)
            with self.assertRaises(ValueError):
                extract_flair_nifti_from_zip(zbytes, max_total_uncompressed_bytes=1024)

    def test_word_boundary_scoring(self) -> None:
        base = DicomSlice(
            source_name="s.dcm", patient_id="", study_uid="1", series_uid="1", series_number=1,
            series_description="AX_T2_FLAIR_PROTOCOL_SEGMENT", protocol_name="", sequence_name="",
            modality="MR", image_type="", instance_number=1, rows=16, cols=16,
            image_position_patient=(0.0, 0.0, 0.0), image_orientation_patient=(1.0, 0.0, 0.0, 0.0, 1.0, 0.0),
            pixel_spacing=(1.0, 1.0), slice_thickness=1.0, spacing_between_slices=None,
            repetition_time=None, echo_time=None, inversion_time=None, pixel_array=np.zeros((16, 16), np.float32),
        )
        sc_ax, reason = score_flair_series([base] * 12)
        self.assertNotIn("non-FLAIR", reason)
        self.assertGreater(sc_ax, 100.0)

        sag_max = copy.copy(base)
        sag_max.series_description = "SAG_FLAIR_POST_CONTRAST_MAX"
        sc_sag, _ = score_flair_series([sag_max] * 12)
        self.assertAlmostEqual(sc_ax - sc_sag, 5.0, places=3)

    def test_bits_stored_masking_and_big_endian_group_0200(self) -> None:
        raw_vals = np.arange(16 * 16, dtype=np.uint16).reshape(16, 16)
        with_overlay = raw_vals | np.uint16(0xA000)
        dcm_u = _build_dicom_bytes(pixel_arr=with_overlay, bits_stored=12, high_bit=11, pixel_rep=0)
        slc_u = parse_dicom_slice(dcm_u, source_name="overlay.dcm")
        self.assertIsNotNone(slc_u)
        np.testing.assert_array_equal(slc_u.pixel_array, raw_vals.astype(np.float32))

        signed_raw = np.full((16, 16), -12, dtype=np.int16)
        signed_encoded = (signed_raw & np.int16(0x0FFF)).astype(np.uint16) | np.uint16(0xF000)
        dcm_s = _build_dicom_bytes(pixel_arr=signed_encoded, bits_stored=12, high_bit=11, pixel_rep=1)
        slc_s = parse_dicom_slice(dcm_s, source_name="signed.dcm")
        self.assertIsNotNone(slc_s)
        np.testing.assert_array_equal(slc_s.pixel_array, signed_raw.astype(np.float32))

        dcm_be = _build_dicom_bytes(
            pixel_arr=raw_vals, bits_stored=16, high_bit=15, big_endian=True, include_group_0200=True
        )
        slc_be = parse_dicom_slice(dcm_be, source_name="be.dcm")
        self.assertIsNotNone(slc_be)
        np.testing.assert_array_equal(slc_be.pixel_array, raw_vals.astype(np.float32))

    def test_candidate_series_fallback(self) -> None:
        arr16 = np.full((16, 16), 100, dtype=np.uint16)
        arr18 = np.full((18, 18), 100, dtype=np.uint16)
        blobs = [
            ("bad1.dcm", _build_dicom_bytes(pixel_arr=arr16, series_uid="1.2.3.1", series_desc="AX_T2_FLAIR", instance_num=1, z_pos=0.0)),
            ("bad2.dcm", _build_dicom_bytes(rows=18, cols=18, pixel_arr=arr18, series_uid="1.2.3.1", series_desc="AX_T2_FLAIR", instance_num=2, z_pos=1.0)),
            ("bad3.dcm", _build_dicom_bytes(pixel_arr=arr16, series_uid="1.2.3.1", series_desc="AX_T2_FLAIR", instance_num=3, z_pos=2.0)),
            ("ok1.dcm", _build_dicom_bytes(pixel_arr=arr16, series_uid="1.2.3.2", series_desc="T2_FLAIR_BACKUP", instance_num=1, z_pos=0.0)),
            ("ok2.dcm", _build_dicom_bytes(pixel_arr=arr16, series_uid="1.2.3.2", series_desc="T2_FLAIR_BACKUP", instance_num=2, z_pos=1.0)),
            ("ok3.dcm", _build_dicom_bytes(pixel_arr=arr16, series_uid="1.2.3.2", series_desc="T2_FLAIR_BACKUP", instance_num=3, z_pos=2.0)),
        ]
        res = convert_dicom_blobs_to_nifti(blobs)
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0].series_uid, "1.2.3.2")
        self.assertNotIn("RAW_PHI_ID", res[0].subject_id)


if __name__ == "__main__":
    unittest.main()
