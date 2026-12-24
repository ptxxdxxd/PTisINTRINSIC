import { describe, expect, it } from 'vitest';
import {
  CsrMatrix,
  TriangleMesh,
  cotanLaplacian,
  edgeLengthsFromPositions,
  gaussianBump,
  laplacianSpectrum,
  lowestSpectrum,
  mulberry32,
  negativeEigenvalueCount,
  plane,
  vertexAreas,
} from '../../src/core/index.ts';
import { ellipsoid, type EmbeddedMesh } from '../support/closed-surfaces.ts';

const pencil = (mesh: TriangleMesh, lengths: Float64Array) => ({
  stiffness: cotanLaplacian(mesh, lengths),
  mass: vertexAreas(mesh, lengths, 'barycentric'),
});

const embedded = ({ mesh, positions }: EmbeddedMesh) =>
  pencil(mesh, edgeLengthsFromPositions(mesh, positions));

/** The same mesh several times over, as one mesh with that many parts. */
function copies({ mesh, positions }: EmbeddedMesh, count: number): EmbeddedMesh {
  const n = mesh.vertexCount;
  return {
    mesh: TriangleMesh.fromFaces(
      count * n,
      Array.from({ length: count }, (_, c) =>
        Array.from(mesh.halfedgeVertex, (v) => v + c * n),
      ).flat(),
    ),
    positions: Float64Array.from({ length: count * 3 * n }, (_, i) => positions[i % (3 * n)]),
  };
}

describe('lowestSpectrum', () => {
  it.each([
    ['a jittered square', () => plane({ resolution: 20, jitter: 0.2, seed: 5 })],
    ['a steep bump', () => gaussianBump({ resolution: 20, height: 1.5, width: 0.3 })],
  ])('finds the same low eigenvalues as the dense solver on %s', (_, surface) => {
    const { mesh, lengths } = surface();
    const { stiffness, mass } = pencil(mesh, lengths);
    const all = laplacianSpectrum(stiffness, mass).values;
    const low = lowestSpectrum(stiffness, mass, 40).values;
    expect(low).toHaveLength(40);
    for (let k = 0; k < 40; k++) {
      expect(Math.abs(low[k] - all[k]), `λ${k}`).toBeLessThan(1e-12 * all[all.length - 1]);
    }
  });

  it('returns M-orthonormal eigenfunctions with L φ = λ M φ', () => {
    const { stiffness, mass } = embedded(ellipsoid(16, 24, [1, 1, 1.5]));
    const n = mass.length;
    const { values, vectors } = lowestSpectrum(stiffness, mass, 24);
    const largest = laplacianSpectrum(stiffness, mass).values[n - 1];
    for (let k = 0; k < 24; k++) {
      const phi = vectors.slice(k * n, (k + 1) * n);
      const image = stiffness.multiply(phi);
      for (let i = 0; i < n; i++) {
        expect(Math.abs(image[i] - values[k] * mass[i] * phi[i])).toBeLessThan(1e-10 * largest);
      }
      for (let l = 0; l <= k; l++) {
        let product = 0;
        for (let i = 0; i < n; i++) product += phi[i] * mass[i] * vectors[l * n + i];
        expect(Math.abs(product - (l === k ? 1 : 0))).toBeLessThan(1e-12);
      }
    }
  });

  it('finds every copy of an eigenvalue repeated more often than the block is wide', () => {
    // Seven spheres that do not touch: every eigenvalue of one occurs seven
    // times or more, the zero eigenvalue included.
    const sphere = ellipsoid(8, 12, [1, 1, 1]);
    const one = embedded(sphere);
    const single = laplacianSpectrum(one.stiffness, one.mass).values;
    const { stiffness, mass } = embedded(copies(sphere, 7));
    const { values } = lowestSpectrum(stiffness, mass, 60);
    for (let k = 0; k < 60; k++) {
      expect(values[k], `λ${k}`).toBeCloseTo(single[Math.floor(k / 7)], 9);
    }
  });

  describe('on a diagonal matrix, where the eigenvalues are known', () => {
    const lowest = (eigenvalues: Float64Array, count: number) => {
      const n = eigenvalues.length;
      const index = eigenvalues.map((_, i) => i);
      const matrix = CsrMatrix.fromTriplets(n, n, index, index, eigenvalues);
      return lowestSpectrum(matrix, new Float64Array(n).fill(1), count).values;
    };

    /** 240 eigenvalues between 0 and 999, each repeated up to 40 times. */
    const clustered = (seed: number) => {
      const random = mulberry32(seed);
      const values: number[] = [];
      while (values.length < 240) {
        const value = 1000 ** random() - 1;
        const copies = 1 + Math.floor(40 * random() ** 2);
        for (let c = 0; c < copies && values.length < 240; c++) values.push(value);
      }
      return Float64Array.from(values).sort();
    };

    it('recovers copies that had not appeared when the residuals first converged', () => {
      // Seeds 1, 3, 5 and 7 fail the inertia count at least once on the way.
      for (const seed of [1, 2, 3, 4, 5, 6, 7]) {
        const exact = clustered(seed);
        const found = lowest(exact, 40);
        for (let k = 0; k < 40; k++) {
          expect(Math.abs(found[k] - exact[k]), `seed ${seed}, λ${k}`).toBeLessThan(1e-9);
        }
      }
    });

    it('throws rather than leave copies out', () => {
      expect(() => lowest(clustered(8), 40)).toThrow(
        /did not converge with 236 basis vectors; found 38 eigenvalues below 1.94\d*, where there are 40/,
      );
    });

    it('goes on with new directions when the Krylov space is used up', () => {
      // Two distinct eigenvalues: S maps the span of the first eight vectors to itself.
      const exact = Float64Array.from({ length: 200 }, (_, i) => (i < 30 ? 0 : 1));
      const found = lowest(exact, 40);
      for (let k = 0; k < 40; k++) expect(found[k]).toBeCloseTo(exact[k], 10);
    });
  });

  it('does not depend on the units of length', () => {
    const { mesh, lengths } = gaussianBump({ resolution: 14, height: 0.5, width: 0.4 });
    const metres = pencil(mesh, lengths);
    const microns = pencil(
      mesh,
      lengths.map((l) => l * 1e6),
    );
    const a = lowestSpectrum(metres.stiffness, metres.mass, 10).values;
    const b = lowestSpectrum(microns.stiffness, microns.mass, 10).values;
    for (let k = 1; k < 10; k++) expect((b[k] * 1e12) / a[k]).toBeCloseTo(1, 9);
  });

  it('rejects a count the mesh is too small for', () => {
    const { mesh, lengths } = plane({ resolution: 6 });
    const { stiffness, mass } = pencil(mesh, lengths);
    expect(() => lowestSpectrum(stiffness, mass, 0)).toThrow(/from 1 to 8 for 49 vertices, got 0/);
    expect(() => lowestSpectrum(stiffness, mass, 9)).toThrow(/got 9/);
    expect(() => lowestSpectrum(stiffness, mass, 2.5)).toThrow(/got 2.5/);
  });
});

describe('negativeEigenvalueCount', () => {
  it('counts the eigenvalues below a shift', () => {
    const { mesh, lengths } = plane({ resolution: 10, jitter: 0.1, seed: 2 });
    const { stiffness, mass } = pencil(mesh, lengths);
    const { values } = laplacianSpectrum(stiffness, mass);
    for (let k = 0; k < values.length - 1; k += 7) {
      const shift = (values[k] + values[k + 1]) / 2;
      const rows: number[] = [];
      const cols: number[] = [];
      const entries: number[] = [];
      for (const [i, j, x] of stiffness.entries()) {
        rows.push(i);
        cols.push(j);
        entries.push(i === j ? x - shift * mass[i] : x);
      }
      const n = mass.length;
      const shifted = CsrMatrix.fromTriplets(n, n, rows, cols, entries);
      expect(negativeEigenvalueCount(shifted), `below ${shift}`).toBe(k + 1);
    }
  });

  it('refuses to count when a pivot vanishes', () => {
    // Eigenvalues ±1, but the first pivot is 0.
    const swap = CsrMatrix.fromTriplets(2, 2, [0, 0, 1, 1], [0, 1, 0, 1], [0, 1, 1, 0]);
    expect(() => negativeEigenvalueCount(swap)).toThrow(/pivot 0/);
  });
});
