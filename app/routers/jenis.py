"""GET /jenis: daftar taksonomi 58 jenis untuk pencarian manual di aplikasi."""

from typing import Annotated

from fastapi import APIRouter, Query

from app.schemas.jenis import Jenis
from app.schemas.umum import Kelompok
from app.services import taksonomi

router = APIRouter(prefix="/jenis", tags=["jenis"])


@router.get("", summary="Daftar jenis sampah")
def daftar_jenis(
    kelompok: Annotated[Kelompok | None, Query(description="Saring per kelompok.")] = None,
) -> list[Jenis]:
    """Server adalah satu-satunya sumber taksonomi 58 jenis; aplikasi tidak menyimpan salinan."""
    return taksonomi.daftar_jenis(kelompok)
