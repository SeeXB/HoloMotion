"""Validate the pinned official Unitree R1 URDF without simulator imports."""

from __future__ import annotations
import argparse
import hashlib
import json
import math
import struct
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MANIFEST = ROOT / "assets/robots/unitree/R1/26dof/manifest.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fail(message: str) -> None:
    raise ValueError(message)


def _link_mass(link: ET.Element) -> float:
    name = link.get("name")
    mass = link.find("inertial/mass")
    inertia = link.find("inertial/inertia")
    if mass is None or inertia is None:
        _fail(f"Link {name} lacks an inertia or mass")
    mass_kg = float(mass.attrib["value"])
    if not math.isfinite(mass_kg) or mass_kg <= 0:
        _fail(f"Invalid mass for {name}: {mass_kg}")

    xx, xy, xz, yy, yz, zz = (
        float(inertia.attrib[key])
        for key in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")
    )
    if not all(map(math.isfinite, (xx, xy, xz, yy, yz, zz))):
        _fail(f"Non-finite inertia matrix for {name}")
    # The leading principal minors of a positive definite matrix are positive.
    det_xy = xx * yy - xy**2
    det_xyz = xx * (yy * zz - yz**2) - xy * (xy * zz - xz * yz)
    det_xyz += xz * (xy * yz - xz * yy)
    if min(xx, det_xy, det_xyz) <= 0:
        _fail(f"Inertia matrix for {name} is not positive definite")
    return mass_kg


def _binary_stl_bounds(path: Path) -> dict[str, list[float]]:
    data = path.read_bytes()
    if len(data) < 84:
        _fail(f"Missing binary STL header: {path}")
    triangles = struct.unpack_from("<I", data, 80)[0]
    triangle = struct.Struct("<12fH")
    if triangles == 0 or len(data) != 84 + triangles * triangle.size:
        _fail(f"Invalid binary STL length: {path}")

    minimum = [math.inf] * 3
    maximum = [-math.inf] * 3
    for record in triangle.iter_unpack(memoryview(data)[84:]):
        for vertex in (3, 6, 9):
            for axis, value in enumerate(record[vertex : vertex + 3]):
                if not math.isfinite(value):
                    _fail(f"Non-finite STL vertex: {path}")
                minimum[axis] = min(minimum[axis], value)
                maximum[axis] = max(maximum[axis], value)
    return {"min": minimum, "max": maximum}


def _wrist_collision_bounds(
    root: ET.Element, urdf_dir: Path, parent_names: set[str]
) -> dict[str, object]:
    bounds = {}
    for side in ("left", "right"):
        name = f"{side}_wrist_roll_link"
        link = root.find(f"link[@name='{name}']")
        if link is None or name in parent_names:
            _fail(f"Expected a terminal wrist roll link: {name}")
        collisions = link.findall("collision")
        if len(collisions) != 1:
            _fail(f"Expected a single wrist collision mesh on {name}")
        collision = collisions[0]
        mesh = collision.find("geometry/mesh")
        origin = collision.find("origin")
        if (
            mesh is None
            or origin is None
            or (
                [float(x) for x in origin.attrib["xyz"].split()] != [0.0] * 3
                or [float(x) for x in origin.attrib["rpy"].split()]
                != [0.0] * 3
                or [float(x) for x in mesh.get("scale", "1 1 1").split()]
                != [1.0] * 3
            )
        ):
            _fail(f"Expected the wrist mesh in the link frame on {name}")
        bounds[name] = _binary_stl_bounds(urdf_dir / mesh.attrib["filename"])
    return bounds


def validate(manifest_path: Path) -> dict[str, object]:
    manifest = json.loads(manifest_path.read_text())
    urdf_path = manifest_path.parent / manifest["urdf"]
    if not urdf_path.is_file():
        _fail(f"URDF does not exist: {urdf_path}")
    actual_sha = _sha256(urdf_path)
    if actual_sha != manifest["urdf_sha256"]:
        _fail(
            f"URDF SHA-256 mismatch: {actual_sha} != {manifest['urdf_sha256']}"
        )

    root = ET.parse(urdf_path).getroot()
    if root.tag != "robot" or root.get("name") != "R1":
        _fail(f"Expected robot name R1, got {root.get('name')!r}")
    links = root.findall("link")
    joints = root.findall("joint")
    actuated = [
        joint
        for joint in joints
        if joint.get("type") == manifest["actuated_joint_type"]
    ]
    fixed = [joint for joint in joints if joint.get("type") == "fixed"]
    actuated_names = [joint.get("name") for joint in actuated]
    fixed_names = [joint.get("name") for joint in fixed]

    if len(links) != manifest["expected_link_count"]:
        _fail(
            f"Expected {manifest['expected_link_count']} links, "
            f"got {len(links)}"
        )
    if len(joints) != manifest["expected_joint_count"]:
        _fail(
            f"Expected {manifest['expected_joint_count']} joints, "
            f"got {len(joints)}"
        )
    if len(actuated) != manifest["dof"]:
        _fail(
            f"Expected {manifest['dof']} revolute joints, got {len(actuated)}"
        )
    if len(fixed) != manifest["expected_fixed_joint_count"]:
        _fail(
            f"Expected {manifest['expected_fixed_joint_count']} fixed joints, "
            f"got {len(fixed)}"
        )
    if actuated_names != manifest["actuated_joint_names"]:
        _fail("Actuated joint order differs from manifest")
    if fixed_names != manifest["fixed_joint_names"]:
        _fail("Fixed joint order differs from manifest")

    link_names = {link.get("name") for link in links}
    joint_names = {joint.get("name") for joint in joints}
    if None in link_names or len(link_names) != len(links):
        _fail("Expected a unique name for each link")
    if None in joint_names or len(joint_names) != len(joints):
        _fail("Expected a unique name for each joint")
    mass_kg = math.fsum(_link_mass(link) for link in links)
    parents = {}
    for joint in joints:
        parent = joint.find("parent")
        child = joint.find("child")
        if parent is None or child is None:
            _fail(f"Joint lacks parent/child: {joint.get('name')}")
        for endpoint in (parent.get("link"), child.get("link")):
            if endpoint not in link_names:
                _fail(
                    f"Joint {joint.get('name')} references missing "
                    f"link {endpoint}"
                )
        child_name = child.get("link")
        if child_name in parents:
            _fail(f"Link has multiple parents: {child_name}")
        parents[child_name] = parent.get("link")

    root_name = manifest["root_link"]
    if link_names - parents.keys() != {root_name}:
        _fail(f"Expected {root_name} to be the only root")
    for name in parents:
        current = name
        ancestors = set()
        while current != root_name:
            if current in ancestors:
                _fail(f"Cycle in joint tree at {current}")
            ancestors.add(current)
            current = parents[current]

    for joint in actuated:
        limits = joint.find("limit")
        if limits is None:
            _fail(f"Joint has no limits: {joint.get('name')}")
        lo, hi, effort, velocity = (
            float(limits.attrib[key])
            for key in ("lower", "upper", "effort", "velocity")
        )
        if (
            not all(map(math.isfinite, (lo, hi, effort, velocity)))
            or lo >= hi
            or effort <= 0
            or velocity <= 0
        ):
            _fail(f"Invalid limits for {joint.get('name')}: {limits.attrib}")

    mesh_refs = [mesh.attrib["filename"] for mesh in root.findall(".//mesh")]
    mesh_hashes = manifest["mesh_sha256"]
    if set(mesh_refs) - mesh_hashes.keys():
        _fail("URDF references meshes absent from the manifest")
    for filename, expected_sha in mesh_hashes.items():
        mesh_path = urdf_path.parent / filename
        if _sha256(mesh_path) != expected_sha:
            _fail(f"Mesh SHA-256 mismatch: {mesh_path}")

    return {
        "urdf": str(urdf_path),
        "urdf_sha256": actual_sha,
        "links": len(links),
        "mass_kg": mass_kg,
        "joints": len(joints),
        "actuated_joints": len(actuated),
        "fixed_joints": len(fixed),
        "meshes_verified": len(mesh_hashes),
        "mesh_references": len(mesh_refs),
        "terminal_wrist_collision_bounds_m": _wrist_collision_bounds(
            root, urdf_path.parent, set(parents.values())
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()
    try:
        result = validate(args.manifest.resolve())
    except (OSError, ET.ParseError, KeyError, TypeError, ValueError) as exc:
        print(f"R1 asset validation failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    print("R1 asset validation passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
