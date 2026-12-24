import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { colorAt, colorRamp, cssGradient } from '../../src/app/colormap.ts';
import { FIELDS, contourStep, fieldRange } from '../../src/app/fields.ts';
import {
  EIGENFUNCTIONS_KEPT,
  LOWEST_EIGENVALUES,
  MESH_VERTEX_LIMIT,
  PRESETS,
  Session,
  coneSectors,
  createSurface,
  surfaceLabel,
  weylCount,
  type GeneratedKind,
} from '../../src/app/model.ts';
import { ComputeService, parseRequest } from '../../src/app/protocol.ts';
import {
  DENSE_EIGEN_LIMIT,
  cotanLaplacian,
  laplacianSpectrum,
  squareNeumannHeatTrace,
  toObj,
  vertexAreas,
} from '../../src/core/index.ts';

const kinds = Object.keys(PRESETS) as GeneratedKind[];
const small = (kind: GeneratedKind) => {
  const spec = PRESETS[kind].spec;
  return spec.kind === 'cone' ? { ...spec, rings: 6 } : { ...spec, resolution: 8 };
};

describe('Session', () => {
  it.each(kinds)(
    'builds the %s preset with consistent fields and a closed Gauss–Bonnet sum',
    (kind) => {
      const { summary, fields, drawing } = new Session(PRESETS[kind].spec, 'input');
      const n = summary.vertices;
      expect(drawing.positions).toHaveLength(3 * n);
      expect(drawing.faces).toHaveLength(3 * summary.faces);
      expect(drawing.edges).toHaveLength(2 * summary.edges);
      expect(summary.vertices - summary.edges + summary.faces).toBe(summary.eulerCharacteristic);
      expect(summary.eulerCharacteristic).toBe(1);
      expect(summary.boundaryLoops).toBe(1);
      expect(Math.abs(summary.gaussBonnetResidual)).toBeLessThan(1e-10);
      expect(summary.totalCurvature).toBeCloseTo(2 * Math.PI, 9);
      expect(summary.exactKnown).toBe(true);
      for (let v = 0; v < n; v++) {
        // Pointwise curvature exists exactly at interior vertices.
        expect(Number.isNaN(fields.gaussian[v])).toBe(fields.boundary[v] === 1);
        expect(fields.area[v]).toBeGreaterThan(0);
        if (!Number.isNaN(fields.error[v])) {
          expect(fields.error[v]).toBe(fields.gaussian[v] - fields.exact[v]);
        }
      }
      expect(fields.area.reduce((a, b) => a + b)).toBeCloseTo(summary.area, 10);
      expect(drawing.lengthsMatchPositions).toBe(kind !== 'cone');
    },
  );

  it('divides by the mixed Voronoi area and weighs the spectrum with barycentric mass', () => {
    // Both choices are stated in docs/METHODS.md; either swapped for the other
    // changes every number a little and breaks nothing else.
    const spec = small('bump');
    const surface = createSurface(spec);
    const session = new Session(spec, 'input');
    const mixed = vertexAreas(surface.mesh, surface.lengths, 'mixed');
    const barycentric = vertexAreas(surface.mesh, surface.lengths, 'barycentric');
    expect(Array.from(session.fields.area)).toEqual(Array.from(mixed));
    expect(Array.from(mixed)).not.toEqual(Array.from(barycentric));
    const reference = laplacianSpectrum(cotanLaplacian(surface.mesh, surface.lengths), barycentric);
    expect(Array.from(session.spectrum().values)).toEqual(Array.from(reference.values));
  });

  it('keeps rounding noise out of the colour scale', () => {
    const flat = new Session(PRESETS.plane.spec, 'input').fields.gaussian;
    expect(fieldRange(flat, 'diverging', FIELDS.gaussian.floor)).toEqual([-1e-9, 1e-9]);
  });

  it('reports the flat square as flat and the cone as flat away from its apex', () => {
    const flat = new Session(PRESETS.plane.spec, 'input').summary;
    expect(flat.maxCurvatureError).toBeLessThan(1e-9);
    expect(flat.apex).toBeNull();
    expect(flat.area).toBeCloseTo(4, 12);

    const session = new Session(PRESETS.cone.spec, 'input');
    expect(session.summary.apex?.computed).toBeCloseTo(1.2, 12);
    expect(session.summary.apex?.exact).toBe(1.2);
    expect(session.summary.maxCurvatureError).toBeLessThan(1e-9);
    expect(Number.isNaN(session.fields.exact[0])).toBe(true);
    expect(session.summary.vertices).toBe(1 + 14 * coneSectors(14));
  });

  it('computes on the intrinsic Delaunay triangulation without changing the surface', () => {
    const spec = PRESETS.cap.spec;
    const input = new Session(spec, 'input');
    const flipped = new Session(spec, 'delaunay');
    expect(input.summary.flips).toBe(0);
    expect(input.summary.nonDelaunay).toBe(input.summary.nonDelaunayInput);
    expect(input.summary.nonDelaunayInput).toBeGreaterThan(0);
    expect(input.summary.smallestCotanWeight).toBeLessThan(0);

    expect(flipped.summary.flips).toBeGreaterThan(0);
    expect(flipped.summary.nonDelaunay).toBe(0);
    expect(flipped.summary.nonDelaunayInput).toBe(input.summary.nonDelaunayInput);
    expect(flipped.summary.smallestCotanWeight).toBeGreaterThan(-1e-12);
    expect(flipped.summary.area).toBeCloseTo(input.summary.area, 12);
    // Same picture, same integrated curvature at every vertex.
    expect(flipped.drawing.faces).toEqual(input.drawing.faces);
    for (let v = 0; v < input.summary.vertices; v++) {
      expect(flipped.fields.angleDefect[v]).toBeCloseTo(input.fields.angleDefect[v], 12);
    }
  });

  it('measures distance from one or several sources and reuses the factorization', () => {
    const session = new Session(small('saddle'), 'delaunay');
    const one = session.distance([40]);
    expect(one[40]).toBe(0);
    expect(Math.max(...one)).toBeGreaterThan(1);
    const two = session.distance([0, 80]);
    expect(Math.abs(two[0] + two[80])).toBeLessThan(1e-12);
    expect(() => session.distance([999])).toThrow(/not a vertex/);
  });

  it('computes the spectrum once, with the continuum curves for the square only', () => {
    const session = new Session(small('plane'), 'input');
    const spectrum = session.spectrum();
    expect(session.spectrum()).toBe(spectrum);
    const n = session.summary.vertices;
    expect(spectrum.values).toHaveLength(n);
    expect(Math.abs(spectrum.values[0])).toBeLessThan(1e-9);
    // The square has side 2: its first non-zero eigenvalue is (π/2)².
    // On this coarse jittered 9 × 9 grid the mesh value is 2.3% low.
    expect(spectrum.values[1] / (Math.PI / 2) ** 2).toBeGreaterThan(0.95);
    expect(spectrum.values[1] / (Math.PI / 2) ** 2).toBeLessThan(1);
    expect(spectrum.vectors).toHaveLength(EIGENFUNCTIONS_KEPT);
    expect(spectrum.vectors[1]).toHaveLength(n);
    expect(spectrum.area).toBeCloseTo(4, 12);
    expect(spectrum.perimeter).toBeCloseTo(8, 12);

    const last = spectrum.times.length - 1;
    expect(spectrum.times[0]).toBeCloseTo(0.25 * session.summary.meanEdgeLength ** 2, 12);
    expect(spectrum.times[last]).toBeCloseTo(4, 12);
    expect(spectrum.trace[0]).toBeGreaterThan(spectrum.trace[last]);
    expect(spectrum.trace[last]).toBeGreaterThan(1);
    expect(spectrum.exactTrace?.[last]).toBe(squareNeumannHeatTrace(4, 2));
    // In between, the continuum square is two-dimensional to the heat kernel
    // up to its boundary term; at t equal to the area almost nothing is left.
    const middle = spectrum.exactDimension ?? new Float64Array();
    expect(middle[0]).toBeGreaterThan(1.5);
    expect(middle[0]).toBeLessThan(2);
    expect(middle[last]).toBeLessThan(0.1);
    expect(spectrum.milliseconds).toBeGreaterThan(0);

    const curved = new Session(small('bump'), 'input').spectrum();
    expect(curved.exactTrace).toBeNull();
    expect(curved.exactDimension).toBeNull();
  });

  it('computes the low end of the spectrum beyond the dense limit', () => {
    const big = new Session({ kind: 'plane', resolution: 34, jitter: 0, seed: 1 }, 'input');
    expect(big.summary.vertices).toBeGreaterThan(DENSE_EIGEN_LIMIT);
    const { complete, values, vectors, times, trace, exactTrace } = big.spectrum();
    expect(complete).toBe(false);
    expect(values).toHaveLength(LOWEST_EIGENVALUES);
    expect(vectors).toHaveLength(EIGENFUNCTIONS_KEPT);
    // The heat trace starts late enough for 64 of 1,225 eigenvalues to give it: what is
    // left is the error of the mesh, under 2% at this resolution, and not of the cut.
    expect(times[0]).toBeCloseTo(12 / values[LOWEST_EIGENVALUES - 1], 12);
    for (let k = 0; k < times.length; k++) {
      expect(Math.abs(trace[k] / (exactTrace?.[k] ?? NaN) - 1)).toBeLessThan(0.02);
    }
  });
});

describe('a mesh from a file', () => {
  const mesh = (obj: string) => ({ kind: 'mesh', name: 'part.obj', obj }) as const;
  const tetrahedron = 'v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 2 3 4\nf 1 4 3\n';

  it('is measured like a built-in surface, with no exact curvature to compare', () => {
    const { summary, fields, drawing } = new Session(mesh(tetrahedron), 'input');
    expect(summary).toMatchObject({ vertices: 4, faces: 4, eulerCharacteristic: 2, apex: null });
    expect(summary.exactKnown).toBe(false);
    expect(summary.totalCurvature).toBeCloseTo(4 * Math.PI, 12);
    expect(fields.angleDefect[0]).toBeCloseTo(Math.PI / 2, 14);
    expect(fields.exact.every(Number.isNaN)).toBe(true);
    expect(summary.maxCurvatureError).toBe(0);
    expect(drawing.upAxis).toBe('y');
    expect(surfaceLabel(mesh(tetrahedron))).toBe('part.obj');
    expect(surfaceLabel(PRESETS.cap.spec)).toBe('Spherical cap');
  });

  it('gives the same numbers for a built-in surface exported and opened again', () => {
    const spec = small('saddle');
    const original = createSurface(spec);
    const obj = toObj(
      { positions: original.positions, faces: original.mesh.halfedgeVertex },
      'saddle',
    );
    const reopened = new Session(mesh(obj), 'delaunay');
    const direct = new Session(spec, 'delaunay');
    expect(reopened.fields.gaussian).toEqual(direct.fields.gaussian);
    expect(reopened.distance([3])).toEqual(direct.distance([3]));
  });

  it('computes every quantity on the sample model', () => {
    const obj = readFileSync(new URL('../../models/spot.obj', import.meta.url), 'utf8');
    const session = new Session(mesh(obj), 'delaunay');
    expect(session.summary.totalCurvature).toBeCloseTo(4 * Math.PI, 9);
    expect(session.summary.nonDelaunay).toBe(0);
    expect(session.distance([0]).every(Number.isFinite)).toBe(true);
    expect(Math.abs(session.spectrum().values[0])).toBeLessThan(1e-10);
    expect(session.spectrum().values[1]).toBeGreaterThan(1);
  });

  it.each([
    ['no geometry', 'hello', /the file has no faces/],
    ['points only', 'v 0 0 0\nv 1 0 0\nv 0 1 0\n', /the file has no faces/],
    ['a vertex no face uses', `v 9 9 9\n${tetrahedron.replace(/\nf.*/g, '')}f 2 3 4\n`, /vertex 0/],
    ['three faces on an edge', `${tetrahedron}v 2 2 2\nf 1 2 5\n`, /edge 0 -> 1 appears twice/],
    ['a face with no area', 'v 0 0 0\nv 1 0 0\nv 2 0 0\nf 1 2 3\n', /face 0 is degenerate/],
  ])('is refused when it has %s', (_, obj, message) => {
    expect(() => new Session(mesh(obj), 'input')).toThrow(message);
  });

  it('is refused above the vertex limit', () => {
    const obj = `${'v 0 0 0\n'.repeat(MESH_VERTEX_LIMIT + 1)}f 1 2 3\n`;
    expect(() => new Session(mesh(obj), 'input')).toThrow(
      'the mesh has 20001 vertices; the limit is 20000',
    );
  });
});

describe('weylCount', () => {
  it('counts the square’s eigenvalues to within its lattice-point error', () => {
    // Neumann eigenvalues of the side-2 square are (π/2)²(m² + n²), m, n ≥ 0.
    const exact = (lambda: number) => {
      let count = 0;
      for (let m = 0; m < 200; m++) {
        for (let n = 0; n < 200; n++) if ((Math.PI / 2) ** 2 * (m * m + n * n) <= lambda) count++;
      }
      return count;
    };
    for (const lambda of [200, 1000, 5000]) {
      const law = weylCount(lambda, 4, 8);
      expect(Math.abs(exact(lambda) - law) / law).toBeLessThan(0.03);
      // Without the boundary term the law undercounts by much more.
      expect(exact(lambda) - weylCount(lambda, 4, 0)).toBeGreaterThan(
        0.5 * (law - weylCount(lambda, 4, 0)),
      );
    }
  });
});

describe('ComputeService', () => {
  it('answers build, distance and spectrum requests and reports errors', () => {
    const service = new ComputeService();
    const early = service.handle({ id: 1, type: 'spectrum' });
    expect(early).toEqual({ id: 1, type: 'error', message: 'no surface has been built yet' });

    const built = service.handle({
      id: 2,
      type: 'build',
      spec: small('bump'),
      triangulation: 'input',
    });
    expect(built.type).toBe('built');
    expect(built.id).toBe(2);
    const distance = service.handle({ id: 3, type: 'distance', sources: [0] });
    expect(distance.type === 'distance' && distance.values[0]).toBe(0);
    const spectrum = service.handle({ id: 4, type: 'spectrum' });
    expect(spectrum.type === 'spectrum' && spectrum.spectrum.values).toHaveLength(81);

    const bad = service.handle({ id: 5, type: 'distance', sources: [] });
    expect(bad).toEqual({ id: 5, type: 'error', message: 'need at least one source vertex' });
    const invalid = service.handle({
      id: 6,
      type: 'build',
      spec: { kind: 'cap', resolution: 8, jitter: 0, seed: 1, radius: 1 },
      triangulation: 'input',
    });
    expect(invalid.type === 'error' && invalid.message).toMatch(/radius must be/);
  });

  it('answers a malformed request with an error under its id, or -1 without one', () => {
    const service = new ComputeService();
    expect(service.handle({ id: 7, type: 'paint' })).toEqual({
      id: 7,
      type: 'error',
      message: 'request.type must be "build", "distance" or "spectrum", got "paint"',
    });
    expect(service.handle('build')).toEqual({
      id: -1,
      type: 'error',
      message: 'request must be an object, got "build"',
    });
  });
});

describe('parseRequest', () => {
  const build = (spec: unknown, triangulation: unknown = 'input') => ({
    id: 1,
    type: 'build',
    spec,
    triangulation,
  });
  const bumpWithoutHeight = { kind: 'bump', resolution: 8, jitter: 0, seed: 1, width: 0.45 };

  it.each(kinds)('passes a valid %s build request through unchanged', (kind) => {
    const message = build(PRESETS[kind].spec, 'delaunay');
    expect(parseRequest(message)).toEqual(message);
  });

  it('passes a mesh build request through unchanged', () => {
    const message = build({ kind: 'mesh', name: 'part.obj', obj: 'v 0 0 0' });
    expect(parseRequest(message)).toEqual(message);
  });

  it.each([
    [null, 'request must be an object, got null'],
    [build({ kind: 'mesh', name: 'part.obj' }), 'request.spec.obj must be a string, got undefined'],
    [[1], 'request must be an object, got an array'],
    [{ id: '1', type: 'spectrum' }, 'request.id must be an integer, got "1"'],
    [{ id: 1.5, type: 'spectrum' }, 'request.id must be an integer, got 1.5'],
    [{ id: { value: 1 }, type: 'spectrum' }, 'request.id must be an integer, got an object'],
    [{ id: 1, type: 'toString' }, 'request.type must be "build", "distance" or "spectrum"'],
    [build({ kind: 'torus' }), 'request.spec.kind must be plane, bump, saddle, cap, cone or mesh'],
    [build('bump'), 'request.spec must be an object, got "bump"'],
    [build({ ...small('bump'), resolution: '8' }), 'request.spec.resolution must be a number'],
    [build(bumpWithoutHeight), 'request.spec.height must be a number, got undefined'],
    [build(small('bump'), 'flipped'), 'request.triangulation must be "input" or "delaunay"'],
    [{ id: 1, type: 'distance', sources: [0, '1'] }, 'request.sources must be an array of numbers'],
    [{ id: 1, type: 'distance', sources: 0 }, 'request.sources must be an array of numbers'],
  ])('rejects %j: %s', (message, error) => {
    expect(() => parseRequest(message)).toThrow(error);
  });

  it("reads only the message's own fields, not inherited ones", () => {
    const inherited: unknown = Object.create({ id: 1, type: 'spectrum' });
    expect(() => parseRequest(inherited)).toThrow('request.id must be an integer, got undefined');
  });

  it('keeps only the fields a request uses, so a __proto__ key changes nothing', () => {
    const spec = small('bump');
    // JSON.parse makes "__proto__" an ordinary own key, as a structured clone of such an object would.
    const message: unknown = JSON.parse(
      `{"__proto__":{"polluted":true},"extra":1,"id":9,"type":"build","triangulation":"input",` +
        `"spec":{"__proto__":{"polluted":true},"note":"x",${JSON.stringify(spec).slice(1)}}`,
    );
    const request = parseRequest(message);
    expect(request).toEqual({ id: 9, type: 'build', triangulation: 'input', spec });
    expect(Object.keys(request).sort()).toEqual(['id', 'spec', 'triangulation', 'type']);
    expect(Object.getPrototypeOf(request)).toBe(Object.prototype);
    expect(request.type === 'build' && Object.getPrototypeOf(request.spec)).toBe(Object.prototype);
    expect(({} as Record<string, unknown>).polluted).toBeUndefined();
  });
});

describe('fields and colours', () => {
  it('centres signed fields on zero and spans the others', () => {
    expect(fieldRange(Float64Array.of(NaN, -1, 3), 'diverging')).toEqual([-3, 3]);
    expect(fieldRange(Float64Array.of(NaN, 2, 5), 'sequential')).toEqual([2, 5]);
    expect(fieldRange(Float64Array.of(7, 7), 'sequential')).toEqual([7, 8]);
    expect(fieldRange(Float64Array.of(0, 0), 'diverging')).toEqual([-1, 1]);
    expect(fieldRange(Float64Array.of(NaN), 'sequential')).toEqual([0, 1]);
    expect(Object.keys(FIELDS)).toHaveLength(7);
  });

  it('draws exact and computed curvature of a flat surface on the same scale', () => {
    // Both are zero up to rounding here. Switching between the two views should not change
    // the scale from ±1e-9 to ±1.
    const { fields } = new Session(PRESETS.plane.spec, 'input');
    const scale = (id: 'gaussian' | 'exact') =>
      fieldRange(fields[id], FIELDS[id].map, FIELDS[id].floor);
    expect(scale('exact')).toEqual(scale('gaussian'));
    expect(scale('exact')).toEqual([-1e-9, 1e-9]);
  });

  it('picks round contour spacings', () => {
    expect(contourStep([0, 2.5])).toBeCloseTo(0.2, 12);
    expect(contourStep([0, 14])).toBe(1);
    expect(contourStep([-3, 3], 6)).toBe(1);
    expect(contourStep([1, 1])).toBe(0);
  });

  it('keeps the sequential map rising in brightness and the diverging map neutral at zero', () => {
    const luminance = ([r, g, b]: readonly number[]) => 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let previous = -1;
    for (let k = 0; k <= 50; k++) {
      const now = luminance(colorAt('sequential', k / 50));
      expect(now).toBeGreaterThan(previous);
      previous = now;
    }
    const [r, g, b] = colorAt('diverging', 0.5);
    expect(r).toBe(g);
    expect(g).toBe(b);
    expect(colorAt('diverging', 0)[2]).toBeGreaterThan(colorAt('diverging', 0)[0]);
    expect(colorAt('diverging', 1)[0]).toBeGreaterThan(colorAt('diverging', 1)[2]);
    expect(colorAt('sequential', -5)).toEqual(colorAt('sequential', 0));
    for (const map of ['sequential', 'diverging'] as const) {
      for (let k = 0; k <= 20; k++) {
        for (const c of colorAt(map, k / 20)) expect(c >= 0 && c <= 1).toBe(true);
      }
    }
    const ramp = colorRamp('diverging', 3);
    expect(Array.from(ramp)).toEqual([59, 77, 191, 255, 237, 237, 237, 255, 181, 5, 38, 255]);
    expect(cssGradient('diverging', 2)).toBe(
      'linear-gradient(to right, rgb(59 77 191), rgb(181 5 38))',
    );
  });
});
