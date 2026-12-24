import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { TriangleMesh, gaussianBump, parseObj, toObj } from '../../src/core/index.ts';

const SQUARE = 'v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n';

describe('parseObj', () => {
  it('reads back exactly what toObj writes', () => {
    const s = gaussianBump({ resolution: 6, jitter: 0.2, seed: 3, height: 0.7, width: 0.3 });
    const { positions, faces } = parseObj(
      toObj({ positions: s.positions, faces: s.mesh.halfedgeVertex }, 'bump'),
    );
    expect(positions).toEqual(s.positions);
    expect(Array.from(faces)).toEqual(Array.from(s.mesh.halfedgeVertex));
  });

  it.each([
    ['plain indices', 'f 1 2 3'],
    ['texture coordinates', 'f 1/4 2/5 3/6'],
    ['normals', 'f 1//7 2//7 3//7'],
    ['both', 'f 1/4/7 2/5/7 3/6/7'],
    ['indices counted from the end', 'f -4 -3 -2'],
    ['tabs and spaces', '  f\t1  2\t3  '],
    ['a trailing comment', 'f 1 2 3 # lid'],
  ])('accepts faces with %s', (_, face) => {
    expect(Array.from(parseObj(SQUARE + face).faces)).toEqual([0, 1, 2]);
  });

  it('cuts polygons into triangles around their first corner', () => {
    expect(Array.from(parseObj(`${SQUARE}v -1 0.5 0\nf 1 2 3 4 5`).faces)).toEqual([
      0, 1, 2, 0, 2, 3, 0, 3, 4,
    ]);
  });

  it('skips everything but vertices and faces, and reads Windows line endings', () => {
    const file =
      'mtllib café.mtl\r\no Würfel\r\nv 0 0 0 1 0.5 0.5\r\nv 1e0 0 0\r\nv 0 1. 0\r\n' +
      'vn 0 0 1\r\nvt 0 0\r\nusemtl rot\r\ns off\r\nf 1 2 3\r\n';
    const { positions, faces } = parseObj(file);
    expect(Array.from(positions)).toEqual([0, 0, 0, 1, 0, 0, 0, 1, 0]);
    expect(Array.from(faces)).toEqual([0, 1, 2]);
  });

  it.each([
    ['v 0 0', 'line 5: a vertex needs three numbers, got "v 0 0"'],
    ['v 0 zero 0', 'line 5: a vertex needs three numbers, got "v 0 zero 0"'],
    ['f 1 2', 'line 5: a face needs three corners, got "f 1 2"'],
    ['f 1 2 5', 'line 5: corner "5" is not one of the 4 vertices before it'],
    ['f 0 1 2', 'line 5: corner "0" is not one of the 4 vertices before it'],
    ['f 1 2 -5', 'line 5: corner "-5" is not one of the 4 vertices before it'],
    ['f 1 2 x/1', 'line 5: corner "x/1" is not one of the 4 vertices before it'],
    ['f 1 2 /3', 'line 5: corner "/3" is not one of the 4 vertices before it'],
  ])('names the line that is wrong: %s', (line, message) => {
    expect(() => parseObj(SQUARE + line)).toThrow(new SyntaxError(message));
  });

  it('returns no faces for a file without geometry', () => {
    expect(parseObj('')).toEqual({ positions: new Float64Array(), faces: new Uint32Array() });
    expect(parseObj('{"not": "an OBJ file"}').faces).toHaveLength(0);
  });

  it('reads the sample model as a closed surface', () => {
    const { positions, faces } = parseObj(
      readFileSync(new URL('../../models/spot.obj', import.meta.url), 'utf8'),
    );
    const mesh = TriangleMesh.fromFaces(positions.length / 3, faces);
    expect(mesh.vertexCount).toBe(2930);
    expect(mesh.eulerCharacteristic()).toBe(2);
    expect(mesh.boundaryLoops()).toHaveLength(0);
  });
});
