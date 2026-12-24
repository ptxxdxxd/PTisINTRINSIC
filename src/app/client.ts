import type { SpectrumData, SurfaceSpec, Triangulation } from './model.ts';
import type { Built, ComputeRequest, ComputeResponse } from './protocol.ts';

interface Pending {
  readonly sentAt: number;
  readonly resolve: (response: ComputeResponse) => void;
  readonly reject: (reason: Superseded) => void;
}
type Body = ComputeRequest extends infer R ? (R extends unknown ? Omit<R, 'id'> : never) : never;

/**
 * How long a request may have been waiting before a new surface abandons it.
 * Starting a worker costs tens of milliseconds, so while a slider is dragged
 * it is quicker to let the small builds finish.
 */
const PATIENCE_MS = 300;

/** Why a request was dropped: the surface it was about has been replaced. */
export class Superseded extends Error {
  override name = 'Superseded';
}

/** Promise interface to the compute worker. Requests are answered in the order they were sent. */
export class ComputeClient {
  private worker = this.startWorker();
  private readonly pending = new Map<number, Pending>();
  private nextId = 1;

  private startWorker(): Worker {
    const worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
    worker.onmessage = (event: MessageEvent<ComputeResponse>) => {
      const request = this.pending.get(event.data.id);
      this.pending.delete(event.data.id);
      request?.resolve(event.data);
    };
    // A worker that fails to load or throws outside a request would otherwise
    // leave every caller waiting forever.
    worker.onerror = (event) => {
      const message = event.message || 'the compute worker failed';
      for (const [id, { resolve }] of this.pending) resolve({ id, type: 'error', message });
      this.pending.clear();
    };
    return worker;
  }

  /**
   * A computation cannot be interrupted from outside, but its worker can be
   * stopped. Nothing is lost: the worker only keeps the surface being replaced.
   */
  private abandonSlowRequests(): void {
    const now = performance.now();
    if (![...this.pending.values()].some(({ sentAt }) => now - sentAt > PATIENCE_MS)) return;
    this.worker.terminate();
    this.worker = this.startWorker();
    for (const { reject } of this.pending.values()) reject(new Superseded());
    this.pending.clear();
  }

  private send(body: Body): Promise<ComputeResponse> {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { sentAt: performance.now(), resolve, reject });
      this.worker.postMessage({ ...body, id });
    });
  }

  async build(spec: SurfaceSpec, triangulation: Triangulation): Promise<Built> {
    this.abandonSlowRequests();
    const response = await this.send({ type: 'build', spec, triangulation });
    if (response.type !== 'built') throw new Error(failure(response));
    return response;
  }

  async distance(sources: readonly number[]): Promise<Float64Array> {
    const response = await this.send({ type: 'distance', sources });
    if (response.type !== 'distance') throw new Error(failure(response));
    return response.values;
  }

  async spectrum(): Promise<SpectrumData> {
    const response = await this.send({ type: 'spectrum' });
    if (response.type !== 'spectrum') throw new Error(failure(response));
    return response.spectrum;
  }
}

function failure(response: ComputeResponse): string {
  return response.type === 'error' ? response.message : `unexpected ${response.type} response`;
}
