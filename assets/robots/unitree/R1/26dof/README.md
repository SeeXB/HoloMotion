# Unitree R1 EDU 26-DOF asset

This directory contains the [official Unitree R1 description][source].
`manifest.json` records the upstream commit and SHA-256 hashes of the URDF
and 44 meshes. The upstream license is in `LICENSE.unitree_ros`.

The URDF has 26 revolute actuator joints, 14 fixed joints, and 41 links. The
ankle A/B rods and constraint links are attached by fixed joints. The
26-action simulation configuration uses the revolute joints. The ankle
pitch and roll joints provide equivalent serial motion in this URDF.

Run the asset-only check from the HoloMotion root with

```bash
source train.env
"$Train_CONDA_PREFIX/bin/python" -m holomotion.scripts.tools.validate_r1_asset
```

The validator uses only Python's standard library.

[source]: https://github.com/unitreerobotics/unitree_ros/blob/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/r1_description/R1.urdf
