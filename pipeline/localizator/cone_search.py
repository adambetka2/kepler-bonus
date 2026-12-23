"""Gaia DR3 cone searches from the ESA Gaia archive, for sources outside the local field table."""

import os
import time
from pathlib import Path

import diskcache
import requests

from common import ROOT
from localizator import gaia_field

ARCHIVE = "https://gea.esac.esa.int/tap-server/tap/sync"


def adql(ra, dec, radius):
    return (
        "SELECT source_id, phot_g_mean_mag, pmra, pmdec, ra, dec FROM gaiadr3.gaia_source "
        f"WHERE 1 = CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra!r}, {dec!r}, {radius / 3600!r})) "
        "AND phot_g_mean_mag <= 25"
    )


def cache_directory():
    return (
        Path(os.environ.get("KBONUS_KERNEL_CACHE", ROOT / "runtime" / "cache"))
        / "gaia-dr3"
    )


class ArchiveUnreachable(RuntimeError):
    """The ESA archive did not answer a cone search after every attempt."""


OVERFLOW = b'<INFO name="QUERY_STATUS" value="OVERFLOW"/>'


def complete(votable):
    """The archive's VOTable, refused when it holds only the first MAXREC rows."""
    if OVERFLOW in votable:
        raise ValueError("The archive truncated the result at its row limit")
    return votable


def fetch(ra, dec, radius, attempts=4, timeout=60):
    """The archive's VOTable for one cone, retried with backoff."""
    error = None
    for attempt in range(attempts):
        try:
            response = requests.post(
                ARCHIVE,
                data={
                    "REQUEST": "doQuery",
                    "LANG": "ADQL",
                    "FORMAT": "votable",
                    "QUERY": adql(ra, dec, radius),
                },
                timeout=timeout,
            )
            response.raise_for_status()
            return complete(response.content)
        except requests.RequestException as exc:
            error = exc
            time.sleep(2**attempt)
    raise ArchiveUnreachable(
        f"ESA Gaia archive unreachable after {attempts} attempts: {error}"
    )


def archive_columns(ra, dec, rad):
    """The archive's columns for one cone (radius in arcsec), from the kept responses or the archive."""
    key = (round(ra, 9), round(dec, 9), rad)
    with diskcache.Cache(str(cache_directory())) as cache:
        votable = cache.get(key)
        if votable is None:
            votable = fetch(ra, dec, rad)
            cache.set(key, votable)
    return gaia_field.votable_columns(votable)
