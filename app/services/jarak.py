"""Perhitungan jarak garis lurus Haversine dan tautan rute Google Maps.

Jarak yang dihitung bukan jarak rute. Navigasi diserahkan ke Google Maps.
"""

from math import asin, cos, radians, sin, sqrt
from urllib.parse import urlencode

JARI_JARI_BUMI_KM = 6371.0


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Jarak garis lurus antara dua titik di permukaan bumi, dalam kilometer."""
    phi1, phi2 = radians(lat1), radians(lat2)
    d_phi = radians(lat2 - lat1)
    d_lambda = radians(lon2 - lon1)
    a = sin(d_phi / 2) ** 2 + cos(phi1) * cos(phi2) * sin(d_lambda / 2) ** 2
    return 2 * JARI_JARI_BUMI_KM * asin(sqrt(a))


def tautan_rute_google_maps(
    lat_asal: float, lon_asal: float, lat_tujuan: float, lon_tujuan: float
) -> str:
    """Tautan rute Google Maps dari posisi pengguna ke lokasi tujuan."""
    parameter = {
        "api": 1,
        "origin": f"{lat_asal},{lon_asal}",
        "destination": f"{lat_tujuan},{lon_tujuan}",
    }
    return "https://www.google.com/maps/dir/?" + urlencode(parameter)
