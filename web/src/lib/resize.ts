type Shares = { first: Int32Array; count: Int32Array; weight: Float32Array; most: number };

/** For every new pixel, the old pixels it is made of and how much each of them counts. */
function shares(from: number, to: number, average: boolean): Shares {
  const scale = from / to;
  const most = average ? Math.ceil(scale) + 1 : 2;
  const [first, count, weight] = [new Int32Array(to), new Int32Array(to), new Float32Array(to * most)];
  for (let i = 0; i < to; i++) {
    if (average) {
      const [start, end] = [i * scale, Math.min((i + 1) * scale, from)];
      first[i] = Math.floor(start);
      for (let j = first[i]!; j < end; j++) {
        weight[i * most + count[i]!++] = (Math.min(j + 1, end) - Math.max(j, start)) / (end - start);
      }
    } else {
      const at = Math.min(Math.max((i + 0.5) * scale - 0.5, 0), from - 1);
      first[i] = Math.min(Math.floor(at), from - 2);
      weight.set([first[i]! + 1 - at, at - first[i]!], i * most);
      count[i] = 2;
    }
  }
  return { first, count, weight, most };
}

/**
 * Colour planes of a photo in a new size, for the network. Browsers each smooth in their own way, so this repeats
 * what the Python package does: average when a photo gets smaller, interpolate linearly when it gets larger.
 */
export function resize({ data, width, height }: ImageData, wide: number, high: number): Float32Array {
  const average = wide <= width && high <= height;
  const [across, down] = [shares(width, wide, average), shares(height, high, average)];
  const plane = wide * high;
  const out = new Float32Array(3 * plane);
  const row = new Float32Array(3 * wide);
  let ready = -1;
  for (let y = 0; y < high; y++) {
    for (let k = 0; k < down.count[y]!; k++) {
      const from = down.first[y]! + k;
      if (from !== ready) narrow(from);
      const weight = down.weight[y * down.most + k]!;
      for (let x = 0; x < wide; x++) {
        for (let channel = 0; channel < 3; channel++) {
          out[channel * plane + y * wide + x]! += weight * row[3 * x + channel]!;
        }
      }
    }
  }
  return out.map(Math.round);

  function narrow(from: number) {
    row.fill(0);
    for (let x = 0; x < wide; x++) {
      for (let k = 0; k < across.count[x]!; k++) {
        const [weight, at] = [across.weight[x * across.most + k]!, 4 * (from * width + across.first[x]! + k)];
        for (let channel = 0; channel < 3; channel++) row[3 * x + channel]! += weight * data[at + channel]!;
      }
    }
    ready = from;
  }
}
