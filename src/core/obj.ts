/**
 * Reads the geometry of a Wavefront OBJ file: its `v` and `f` lines. Normals,
 * texture coordinates, materials and groups are skipped.
 */
export interface ObjGeometry {
  /** xyz per vertex. */
  readonly positions: Float64Array;
  /** Three 0-based vertex indices per triangle. */
  readonly faces: Uint32Array;
}

/**
 * A face with more than three corners is cut into triangles that share its
 * first corner. For a quad that is not flat the choice of diagonal changes the
 * surface, and the file does not say which was meant.
 *
 * @throws SyntaxError naming the line that cannot be read.
 */
export function parseObj(text: string): ObjGeometry {
  const positions: number[] = [];
  const faces: number[] = [];
  for (const [index, line] of text.split(/\r?\n/).entries()) {
    const [keyword, ...tokens] = line.split('#', 1)[0].trim().split(/\s+/);
    if (keyword === 'v') {
      // Anything after x, y and z is a weight or a colour.
      const xyz = tokens.slice(0, 3).map(Number);
      if (xyz.length < 3 || !xyz.every(Number.isFinite)) {
        throw new SyntaxError(`line ${index + 1}: a vertex needs three numbers, got "${line}"`);
      }
      positions.push(...xyz);
    } else if (keyword === 'f') {
      if (tokens.length < 3) {
        throw new SyntaxError(`line ${index + 1}: a face needs three corners, got "${line}"`);
      }
      const corners = tokens.map((token) => cornerVertex(token, positions.length / 3, index + 1));
      for (let c = 2; c < corners.length; c++) faces.push(corners[0], corners[c - 1], corners[c]);
    }
  }
  return { positions: Float64Array.from(positions), faces: Uint32Array.from(faces) };
}

/** The vertex of a corner written as v, v/vt, v//vn or v/vt/vn. */
function cornerVertex(token: string, vertexCount: number, lineNumber: number): number {
  const written = Number(token.split('/', 1)[0]);
  // Positive numbers count from 1; negative ones count back from the latest vertex.
  const vertex = written < 0 ? vertexCount + written : written - 1;
  if (!Number.isInteger(vertex) || vertex < 0 || vertex >= vertexCount) {
    throw new SyntaxError(
      `line ${lineNumber}: corner "${token}" is not one of the ${vertexCount} vertices before it`,
    );
  }
  return vertex;
}
