#!/usr/bin/env python3
"""Create and immediately verify the local source-pinned pydca attestation."""

import argparse
import inspect
import json
import platform
from pathlib import Path

import pydca
from pydca.meanfield_dca.meanfield_dca import MeanFieldDCA

from esmfold_experiment.dca import (
    ATTESTATION_SCHEMA_VERSION,
    DCA_PYTHON_VERSION,
    DCA_RUNTIME_DEPENDENCIES,
    PYDCA_PACKAGE_SHA256,
    PYDCA_SOURCE_REPOSITORY,
    PYDCA_UPSTREAM_COMMIT,
    _canonical_digest,
    _git_identity,
    _installed_distribution_versions,
    _runtime_dependency_versions,
    _sha256,
    deterministic_package_sha256,
    mean_field_dca_class_fingerprint,
    verify_pydca_runtime,
)
from esmfold_experiment.io import atomic_write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-repository-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    source_root = args.source_repository_root.resolve()
    commit, clean = _git_identity(source_root)
    if commit != PYDCA_UPSTREAM_COMMIT or not clean:
        raise RuntimeError("pydca source cache is dirty or at the wrong commit")
    source_hash = deterministic_package_sha256(source_root / "pydca")
    if source_hash != PYDCA_PACKAGE_SHA256:
        raise RuntimeError("pydca source package does not match trusted hash")

    module_root = Path(pydca.__file__).resolve().parent
    installed_hash = deterministic_package_sha256(module_root)
    if installed_hash != PYDCA_PACKAGE_SHA256:
        raise RuntimeError("installed pydca package does not match trusted hash")
    class_source = inspect.getsourcefile(MeanFieldDCA)
    if class_source is None:
        raise RuntimeError("cannot locate imported MeanFieldDCA source")
    class_file = Path(class_source).resolve()
    class_relative = class_file.relative_to(module_root).as_posix()
    dependencies = _runtime_dependency_versions()
    if dependencies != DCA_RUNTIME_DEPENDENCIES:
        raise RuntimeError("DCA dependencies do not match trusted pins")
    if platform.python_version() != DCA_PYTHON_VERSION:
        raise RuntimeError("DCA Python runtime does not match trusted pin")

    installed_distributions = _installed_distribution_versions()
    payload = {
        "schema_version": ATTESTATION_SCHEMA_VERSION,
        "backend": "pydca.meanfield_dca.meanfield_dca.MeanFieldDCA",
        "source_repository": PYDCA_SOURCE_REPOSITORY,
        "source_commit": PYDCA_UPSTREAM_COMMIT,
        "source_repository_root": str(source_root),
        "source_package_sha256": source_hash,
        "installed_module_root": str(module_root),
        "installed_package_sha256": installed_hash,
        "class_file_relative": class_relative,
        "class_file_sha256": _sha256(class_file),
        "class_runtime_sha256": mean_field_dca_class_fingerprint(MeanFieldDCA),
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "dependencies": dependencies,
        "installed_distributions": installed_distributions,
        "installed_distributions_sha256": _canonical_digest(
            {"distributions": installed_distributions}
        ),
    }
    atomic_write_json(payload, args.output)
    verified = verify_pydca_runtime(args.output)
    print(
        json.dumps(
            {
                "attestation": str(verified.attestation_path),
                "attestation_sha256": verified.attestation_sha256,
                "backend": verified.backend,
                "package_sha256": verified.package_sha256,
                "source_commit": verified.version,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
