/**
 * The lowest eigenvalues of a large mesh, by block Lanczos with shift-invert.
 *
 * With ψ = M^{1/2} φ, the pencil L φ = λ M φ has the same eigenvectors as
 *
 *     S = M^{1/2} (L + σM)⁻¹ M^{1/2},    S ψ = θ ψ,    θ = 1 / (λ + σ),
 *
 * and the smallest λ become the largest θ, which is where a Krylov method
 * converges first. L + σM is positive definite for σ > 0, so one sparse
 * Cholesky factorization turns every product with S into two triangular solves.
 *
 * The basis is orthogonalized in full at every step. That costs more than the
 * three-term recurrence, and in return rounding cannot produce the spurious
 * copies of eigenvalues that the recurrence is known for.
 *
 * A Krylov method can miss a copy of a repeated eigenvalue, and symmetric
 * surfaces have many. Nothing in the residuals would show it, so the result is
 * checked independently: the number of eigenvalues below a point μ just short
 * of the last one found is counted from the inertia of L − μM.
 *
 * R. G. Grimes, J. G. Lewis and H. D. Simon, "A Shifted Block Lanczos Algorithm
 * for Solving Sparse Symmetric Generalized Eigenproblems", SIAM J. Matrix Anal.
 * Appl. 15(1), 1994.
 */
import { SparseCholesky, negativeEigenvalueCount } from './cholesky.ts';
import { symmetricEigen } from './eigen.ts';
import { mulberry32 } from './random.ts';
import { CsrMatrix } from './sparse.ts';
import { inverseRootMass, type LaplacianSpectrum } from './spectrum.ts';

/** Vectors added to the basis at a time. */
const BLOCK = 4;

/** Accepted relative error of θ, and so of λ + σ. */
const TOLERANCE = 1e-10;

/** How far below the last eigenvalue the count is checked, relative to λ + σ. */
const COUNT_MARGIN = 1e-6;

/**
 * The `count` lowest eigenpairs of L φ = λ M φ for a positive semidefinite
 * stiffness matrix and a positive lumped mass. Throws when they cannot be
 * found to a relative accuracy of 1e-10, or when the inertia count shows that
 * one is missing.
 */
export function lowestSpectrum(
  stiffness: CsrMatrix,
  mass: Float64Array,
  count: number,
): LaplacianSpectrum {
  const n = stiffness.rows;
  const scale = inverseRootMass(stiffness, mass);
  if (!Number.isInteger(count) || count < 1 || 4 * (count + BLOCK) > n) {
    throw new RangeError(
      `count must be from 1 to ${Math.floor(n / 4) - BLOCK} for ${n} vertices, got ${count}`,
    );
  }
  // λ has the units of 1/area; 1/(total area) is below every nonzero λ of an
  // ordinary surface and far enough from 0 to keep L + σM well conditioned.
  const shift = 1 / mass.reduce((a, b) => a + b);
  const factor = SparseCholesky.factor(plusScaledMass(stiffness, mass, shift));
  const applyS = (x: Float64Array) =>
    factor.solve(x.map((value, i) => value / scale[i])).map((value, i) => value / scale[i]);

  const random = mulberry32(1);
  const randomVector = () => Float64Array.from({ length: n }, () => random() - 0.5);
  const basis: Float64Array[] = [];
  for (let c = 0; c < BLOCK; c++) appendOrthogonal(basis, randomVector(), randomVector);

  // Column j of the projection QᵀSQ, down to the last row its image S q_j reaches.
  const projection: Float64Array[] = [];
  // There are no more than n orthogonal vectors to be had.
  const largestBasis = Math.min(n, 8 * count + 100);
  let nextCheck = 2 * count;
  let missing = '';
  while (projection.length + 2 * BLOCK <= largestBasis) {
    const start = projection.length;
    const images = basis.slice(start, start + BLOCK).map(applyS);
    for (const image of images) appendOrthogonal(basis, image.slice(), randomVector);
    for (const image of images) projection.push(Float64Array.from(basis, (q) => dot(q, image)));
    const m = projection.length;
    if (m < nextCheck) continue;
    nextCheck = m + count / 2;

    const ritz = ritzPairs(projection);
    if (!converged(projection, ritz, count)) continue;
    const values = Float64Array.from(
      { length: count },
      (_, k) => 1 / ritz.values[m - 1 - k] - shift,
    );
    // Short of the last eigenvalue, not past it: the next one may be another
    // copy of the last, and then there is no gap to put μ in.
    const last = values[count - 1];
    const mu = last - COUNT_MARGIN * (last + shift);
    const found = values.filter((x) => x < mu).length;
    const present = negativeEigenvalueCount(plusScaledMass(stiffness, mass, -mu));
    if (found !== present) {
      missing = `; found ${found} eigenvalues below ${mu}, where there are ${present}`;
      continue;
    }

    const vectors = new Float64Array(count * n);
    for (let k = 0; k < count; k++) {
      const phi = vectors.subarray(k * n, (k + 1) * n);
      for (let j = 0; j < m; j++) addScaled(phi, ritz.vectors[(m - 1 - k) * m + j], basis[j]);
      for (let i = 0; i < n; i++) phi[i] *= scale[i];
    }
    return { values, vectors };
  }
  throw new Error(
    `the lowest ${count} eigenvalues did not converge with ${projection.length} basis vectors${missing}`,
  );
}

/** Eigenpairs of the leading square block of the projection, θ ascending. */
function ritzPairs(projection: readonly Float64Array[]) {
  const m = projection.length;
  const square = new Float64Array(m * m);
  // symmetricEigen reads the entries with column ≤ row.
  for (let i = 0; i < m; i++) {
    for (let j = 0; j <= i; j++) square[i * m + j] = projection[i][j];
  }
  return symmetricEigen(square, m);
}

/**
 * Whether the `count` largest Ritz values satisfy ‖Sψ − θψ‖ ≤ TOLERANCE · θ,
 * which bounds the distance from θ to an eigenvalue of S. For ψ = Q s the
 * residual lies in the block after the basis, so its norm needs only the
 * bottom of the projection and the last entries of s.
 */
function converged(
  projection: readonly Float64Array[],
  ritz: ReturnType<typeof ritzPairs>,
  count: number,
): boolean {
  const m = projection.length;
  for (let k = m - count; k < m; k++) {
    let square = 0;
    for (let row = m; row < m + BLOCK; row++) {
      let sum = 0;
      for (let j = m - BLOCK; j < m; j++) sum += projection[j][row] * ritz.vectors[k * m + j];
      square += sum * sum;
    }
    if (!(Math.sqrt(square) <= TOLERANCE * ritz.values[k])) return false;
  }
  return true;
}

/**
 * Orthonormalizes `vector` against the basis and appends it. A vector that
 * already lies in the span is replaced by a fresh random one.
 */
function appendOrthogonal(
  basis: Float64Array[],
  vector: Float64Array,
  randomVector: () => Float64Array,
): void {
  let candidate = vector;
  for (;;) {
    const before = Math.sqrt(dot(candidate, candidate));
    // Twice: the first pass leaves rounding errors relative to `before`, which
    // matter when most of the vector is removed.
    for (let pass = 0; pass < 2; pass++) {
      for (const q of basis) addScaled(candidate, -dot(q, candidate), q);
    }
    const after = Math.sqrt(dot(candidate, candidate));
    if (after > 1e-14 * before) {
      basis.push(candidate.map((x) => x / after));
      return;
    }
    candidate = randomVector();
  }
}

function dot(a: Float64Array, b: Float64Array): number {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += a[i] * b[i];
  return sum;
}

/** target += factor · x */
function addScaled(target: Float64Array, factor: number, x: Float64Array): void {
  for (let i = 0; i < target.length; i++) target[i] += factor * x[i];
}

/** L + factor · M. */
function plusScaledMass(stiffness: CsrMatrix, mass: Float64Array, factor: number): CsrMatrix {
  const rows: number[] = [];
  const cols: number[] = [];
  const values: number[] = [];
  for (const [i, j, x] of stiffness.entries()) {
    rows.push(i);
    cols.push(j);
    values.push(i === j ? x + factor * mass[i] : x);
  }
  return CsrMatrix.fromTriplets(stiffness.rows, stiffness.cols, rows, cols, values);
}
