"""Resolve public PyPI wheels and install their import trees without executing them.

The investigator's Python runtime is fixed. Existing distributions must satisfy
the request; changing them mid-investigation would invalidate earlier results.
New wheels and their dependency metadata are acquired through the same pinned
GET broker as every other file. A complete batch becomes visible in one rename.
"""

import shutil
import stat
import sys
import sysconfig
import tempfile
from dataclasses import dataclass
from email.parser import BytesParser
from importlib.metadata import distributions
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.tags import sys_tags
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import InvalidVersion, Version
from resolvelib import AbstractProvider, BaseReporter, Resolver
from resolvelib.resolvers import ResolutionError, ResolutionTooDeep

from .cases import digest
from .public_research import ResearchError
from .web_workspace import permitted_source, safe_relative


@dataclass(frozen=True)
class Candidate:
    name: str
    version: Version
    extras: frozenset
    filename: str = ""
    url: str = ""
    sha256: str = ""


class Wheels(AbstractProvider):
    def __init__(self, journal, vendor):
        self.journal = journal
        self.tags = {t: i for i, t in enumerate(sys_tags())}
        self.existing = {}
        paths = [Path(sysconfig.get_path("purelib")), Path(sysconfig.get_path("platlib"))]
        for batch in sorted(vendor.glob("batch-*")):
            if batch.is_symlink() or not batch.is_dir():
                raise ResearchError("Invalid vendor batch directory")
            paths.append(batch)
        # Never run package startup hooks or import installed, third-party code.
        for d in distributions(path=list(dict.fromkeys(map(str, paths)))):
            name = canonicalize_name(d.metadata["Name"])
            self.existing.setdefault(name, d)
        self.blobs = {}
        self.indices = {}

    def identify(self, requirement_or_candidate):
        return canonicalize_name(requirement_or_candidate.name)

    def get_preference(self, identifier, **kwargs):
        return (identifier not in self.existing, identifier)

    def find_matches(self, identifier, requirements, incompatibilities):
        reqs = list(requirements[identifier])
        extras = frozenset(e for req in reqs for e in req.extras)
        if identifier in self.existing:
            candidates = [Candidate(identifier, Version(self.existing[identifier].version), extras)]
        else:
            candidates = [
                Candidate(identifier, version, extras, *values) for version, values in self.index(identifier)
            ]
        incompatible = set(incompatibilities[identifier])
        return [
            c for c in candidates if c not in incompatible and all(self.is_satisfied_by(r, c) for r in reqs)
        ]

    def index(self, name):
        import json

        if name in self.indices:
            return self.indices[name]
        permitted_source(name)
        row = self.journal.fetch(f"https://pypi.org/pypi/{name}/json")
        data = json.loads(self.journal.small(row))
        if canonicalize_name(data["info"]["name"]) != name:
            raise ResearchError("PyPI returned the wrong distribution")
        py_version = ".".join(map(str, sys.version_info[:3]))
        available = []
        for version_text, files in data["releases"].items():
            try:
                version = Version(version_text)
            except InvalidVersion:
                continue
            matches = []
            for f in files:
                if f["packagetype"] != "bdist_wheel" or f.get("yanked"):
                    continue
                if f.get("requires_python") and not SpecifierSet(f["requires_python"]).contains(py_version):
                    continue
                distribution, v, _, tags = parse_wheel_filename(f["filename"])
                indices = [self.tags[t] for t in tags if t in self.tags]
                if distribution == name and v == version and indices:
                    matches.append((min(indices), f["filename"], f["url"], f["digests"]["sha256"]))
            if matches:
                _, filename, url, checksum = min(matches)
                if not url.startswith("https://files.pythonhosted.org/"):
                    raise ResearchError("Unexpected PyPI wheel source")
                available.append((version, (filename, url, checksum)))
        self.indices[name] = sorted(available, reverse=True)
        return self.indices[name]

    def is_satisfied_by(self, requirement, candidate):
        return requirement.extras.issubset(candidate.extras) and requirement.specifier.contains(
            candidate.version
        )

    def blob(self, candidate):
        if candidate.sha256 not in self.blobs:
            row = self.journal.fetch(candidate.url)
            if row["body_sha256"] != candidate.sha256:
                raise ResearchError("PyPI wheel digest does not match the acquired file")
            self.blobs[candidate.sha256] = self.journal.path(row)
        return self.blobs[candidate.sha256]

    def get_dependencies(self, candidate):
        if candidate.name in self.existing:
            raw = self.existing[candidate.name].requires or []
        else:
            with ZipFile(self.blob(candidate)) as wheel:
                names = [
                    n for n in wheel.namelist() if n.count("/") == 1 and n.endswith(".dist-info/METADATA")
                ]
                if len(names) != 1 or wheel.getinfo(names[0]).file_size > 16 << 20:
                    raise ResearchError("Wheel requires a single readable METADATA file")
                metadata = BytesParser().parsebytes(wheel.read(names[0]))
            if (
                canonicalize_name(metadata["Name"]) != candidate.name
                or Version(metadata["Version"]) != candidate.version
            ):
                raise ResearchError("Wheel metadata and indexed name/version differ")
            if metadata.get("Requires-Python") and not SpecifierSet(metadata["Requires-Python"]).contains(
                ".".join(map(str, sys.version_info[:3]))
            ):
                raise ResearchError("Incompatible wheel Requires-Python")
            raw = metadata.get_all("Requires-Dist", [])
        deps = []
        for value in raw:
            req = Requirement(value)
            if req.marker and not any(
                req.marker.evaluate({"extra": extra}) for extra in ("", *candidate.extras)
            ):
                continue
            if req.url:
                raise ResearchError(
                    f"{candidate.name} declares a non-index dependency; use verified PyPI wheels"
                )
            deps.append(req)
        return deps


def unpack(blob, staging, existing, files, remaining):
    with ZipFile(blob) as wheel:
        for member in wheel.infolist():
            relative = safe_relative(member.filename.rstrip("/"))
            if member.is_dir():
                continue
            kind = stat.S_IFMT(member.external_attr >> 16)
            if kind not in (0, stat.S_IFREG):
                raise ResearchError("Wheel contains a link or non-regular file")
            if relative.parts[0].endswith(".data"):
                if len(relative.parts) < 3 or relative.parts[1] not in ("platlib", "purelib"):
                    # The broker supplies importable libraries, not OS integration.
                    if len(relative.parts) > 2 and relative.parts[1] in ("scripts", "headers"):
                        continue
                    raise ResearchError("Wheel needs an external installation layout")
                relative = Path(*relative.parts[2:])
            if relative.name.endswith(".pth"):
                raise ResearchError(
                    "Wheel needs a site startup file; workspace packages do not execute .pth files"
                )
            if any((base / relative).exists() for base in existing):
                raise ResearchError(f"Wheel file collides with an earlier batch: {relative}")
            target = staging / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                raise ResearchError(f"Duplicate wheel destination: {relative}")
            if member.file_size > remaining[0]:
                raise ResearchError("Wheel unpacking exceeds remaining snapshot disk allowance")
            remaining[0] -= member.file_size
            with wheel.open(member) as source, target.open("xb") as out:
                shutil.copyfileobj(source, out, length=1 << 20)
            if target.stat().st_size != member.file_size:
                raise ResearchError("Incomplete wheel member")
            files[str(relative)] = digest(target)


def install(spec, workspace, journal, receipt):
    try:
        req = Requirement(spec)
        if req.url or req.marker:
            raise ResearchError("Use a PyPI package name with optional version constraints and extras")
        permitted_source(req.name)
        vendor = workspace / "vendor"
        if vendor.is_symlink():
            raise ResearchError("vendor cannot be a symlink")
        vendor.mkdir(exist_ok=True)
        # The host must never follow a workspace-created link while inspecting
        # distribution metadata or comparing collisions with a prior batch.
        from .research_workspace import _tree_safe

        _tree_safe(vendor)
        solver = Wheels(journal, vendor)
        resolution = Resolver(solver, BaseReporter()).resolve([req], max_rounds=10000)
        files, packages = {}, []
        existing = list(vendor.glob("batch-*"))
        fetched = sum(r["body_bytes"] for r in receipt["requests"])
        remaining = [
            min(shutil.disk_usage(workspace).free // 8, receipt["acquisition_budget_bytes"] - fetched)
        ]
        with tempfile.TemporaryDirectory(dir=journal.mailbox, prefix=".wheels-") as tmp:
            staging = Path(tmp) / "site"
            staging.mkdir()
            for name, c in sorted(resolution.mapping.items()):
                packages.append(
                    {
                        "name": name,
                        "version": str(c.version),
                        "source": c.url or "installed",
                        "wheel": c.filename,
                        "sha256": c.sha256,
                    }
                )
                if c.url:
                    unpack(solver.blob(c), staging, existing, files, remaining)
            if files:
                batch = vendor / ("batch-" + receipt["request_sha256"][:20])
                if batch.exists() or batch.is_symlink():
                    raise ResearchError("Package batch already exists")
                staging.rename(batch)
                receipt["workspace_files"] = {
                    str(batch.relative_to(workspace) / key): checksum for key, checksum in files.items()
                }
        receipt["packages"] = packages
        detail = ", ".join(f"{p['name']}=={p['version']}" for p in packages)
        return [
            {
                "url": f"https://pypi.org/project/{req.name}/",
                "title": "Workspace Python environment",
                "text": f"Available for ordinary imports in this workspace and frozen strategies: {detail}.",
                "retrieval_kind": "workspace_package",
            }
        ]
    except (ResolutionError, ResolutionTooDeep, BadZipFile, KeyError) as exc:
        raise ResearchError(
            f"Cannot resolve or install this package for the current Python runtime: {exc}"
        ) from exc
