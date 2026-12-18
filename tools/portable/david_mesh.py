"""Offline importer for SMK KAS2232. Supply the original binary STL and output path."""
import hashlib
from pathlib import Path
import struct
import sys

SHA = "ba9f6b5e67981f340bae43a5b2b284a35b5f108cc9c6d654e43309e9e08d0e66"


def vertex_key(x, y, z, mode):
    if mode == "--full":
        return x, y, z
    cell = 0.65
    if mode == "--portrait":
        # Object-space bands of the cast. Keep the orbital ridges and
        # lips dense even when the camera moves around the sculpture.
        cell = 0.8
        if y < 60 and z > 84:
            cell = 0.55
            if 117 < z < 143 or 85 < z < 109:
                cell = 0.36
    return cell, int(x/cell), int(y/cell), int(z/cell)


def convert(data, mode):
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError("expected the original SMK KAS2232 STL")
    # Cluster adjacent vertices, average incident triangle corners.
    # Rotate STL +Z into camera +Y while preserving handedness.
    cells = {}
    vertices = []
    faces = bytearray()
    for face in struct.iter_unpack("<12x9f2x", memoryview(data)[84:]):
        ids = []
        for k in (0, 3, 6):
            x,y,z = face[k:k+3]
            key = vertex_key(x, y, z, mode)
            idx = cells.get(key)
            if idx is None:
                idx = len(vertices)
                cells[key] = idx
                vertices.append([0.,0.,0.,0])
            sums = vertices[idx]
            sums[0] += x-66.6
            sums[1] += z-100
            sums[2] += 69.2-y
            sums[3] += 1
            ids.append(idx)
        if len(set(ids)) == 3:
            faces.extend(struct.pack("<III",*ids))
    buf = bytearray(struct.pack("<4sII", b"NXM1",len(vertices),len(faces)//12))
    for x,y,z,n in vertices:
        buf.extend(struct.pack("<hhh",*(round(t*320/n) for t in (x,y,z))))
    buf.extend(faces)
    print("vertices",len(vertices),"triangles",len(faces)//12,"sha256",hashlib.sha256(buf).hexdigest())
    return buf


if __name__ == "__main__":
    mode = sys.argv[3] if len(sys.argv) == 4 else "--portrait"
    if len(sys.argv) not in (3,4) or mode not in ("--portrait","--full","--uniform"):
        raise SystemExit("usage: david_mesh.py ORIGINAL.stl OUT.nxm [--portrait|--uniform|--full]")
    result = convert(Path(sys.argv[1]).read_bytes(), mode)
    with Path(sys.argv[2]).open("xb") as out:
        out.write(result)
