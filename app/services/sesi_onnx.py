"""Pembuatan sesi ONNX Runtime bersama untuk semua model server.

Semua model (YOLO SmartWaste, YOLO11s-cls 58 jenis, OpenCLIP, MobileNetV2)
dijalankan di CPU dengan pengaturan yang sama. Dengan ONNX_HEMAT_MEMORI=true
(bawaan), arena memori CPU dan pola memori dimatikan: pemakaian RAM puncak
turun, dengan waktu inferensi sedikit lebih lama. Ini penting untuk hosting
dengan RAM kecil.
"""

from pathlib import Path

import onnxruntime as ort

from app.config import ambil_pengaturan


def buat_sesi(path: Path) -> ort.InferenceSession:
    pengaturan = ambil_pengaturan()
    opsi = ort.SessionOptions()
    if pengaturan.onnx_jumlah_utas > 0:
        opsi.intra_op_num_threads = pengaturan.onnx_jumlah_utas
    opsi.inter_op_num_threads = 1
    if pengaturan.onnx_hemat_memori:
        opsi.enable_cpu_mem_arena = False
        opsi.enable_mem_pattern = False
    return ort.InferenceSession(str(path), sess_options=opsi, providers=["CPUExecutionProvider"])
