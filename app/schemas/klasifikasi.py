"""Skema POST /klasifikasi-12 (khusus pengujian, Keputusan 3)."""

from pydantic import BaseModel, Field

from app.schemas.umum import Label12, Peluang


class PeluangLabel(BaseModel):
    label: Label12
    peluang: Peluang


class HasilKlasifikasi12(BaseModel):
    """Tiga label MobileNetV2 teratas, urut dari peluang terbesar."""

    prediksi: list[PeluangLabel] = Field(min_length=1, max_length=3)
