"""Authoritative external dataset source metadata."""

from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass(frozen=True)
class Source:
    """A downloadable object and its authoritative validation metadata."""

    name: str
    url: str
    expected_bytes: Optional[int] = None
    checksum_algorithm: Optional[str] = None
    checksum: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.name or not self.url:
            raise ValueError("source name and URL must be non-empty")
        if self.expected_bytes is not None and self.expected_bytes < 0:
            raise ValueError("expected_bytes must be non-negative")
        if (self.checksum_algorithm is None) != (self.checksum is None):
            raise ValueError("checksum_algorithm and checksum must be provided together")


TRROSETTA_SOURCES: Tuple[Source, ...] = (
    Source(
        name="15051.tar.bz2",
        url="https://yanglab.qd.sdu.edu.cn/trRosetta/benchmark/15051.tar.bz2",
        expected_bytes=2_093_125,
    ),
    Source(
        name="pdb.tar.bz2",
        url="https://yanglab.qd.sdu.edu.cn/trRosetta/benchmark/pdb.tar.bz2",
        expected_bytes=797_836_531,
    ),
    Source(
        name="npz.tar.bz2",
        url="https://yanglab.qd.sdu.edu.cn/trRosetta/benchmark/npz.tar.bz2",
        expected_bytes=21_756_341_825,
    ),
)

UNIREF_2021_04_SOURCE = Source(
    name="uniref2021_04.tar.gz",
    url=(
        "https://ftp.uniprot.org/pub/databases/uniprot/previous_releases/"
        "release-2021_04/uniref/uniref2021_04.tar.gz"
    ),
    expected_bytes=169_188_630_923,
    checksum_algorithm="md5",
    checksum="444f0a7062a65a988ba1d5949d1d6419",
)
