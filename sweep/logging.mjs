/* Gzipped JSONL shard writers with atomic finalize (.part -> rename), and a matching
 * line reader. A killed worker leaves only .part files, so a resumed run never
 * double-counts rows: jobs re-run whole or not at all. */
import { createWriteStream, createReadStream, renameSync, mkdirSync } from "node:fs";
import { createGzip, createGunzip } from "node:zlib";
import { createInterface } from "node:readline";
import { dirname } from "node:path";

export function mkShardWriter(finalPath) {
  mkdirSync(dirname(finalPath), { recursive: true });
  const partPath = finalPath + ".part";
  const gzip = createGzip({ level: 6 });
  const sink = createWriteStream(partPath);
  gzip.pipe(sink);
  let rows = 0;
  return {
    write(obj) {
      rows++;
      return gzip.write(JSON.stringify(obj) + "\n");
    },
    async finalize() {
      await new Promise((res, rej) => {
        sink.on("close", res);
        sink.on("error", rej);
        gzip.end();
      });
      renameSync(partPath, finalPath);
      return rows;
    },
    get rows() { return rows; },
  };
}

/** Async-iterate parsed rows of a .jsonl.gz shard with constant memory. */
export async function* readShard(path) {
  const rl = createInterface({
    input: createReadStream(path).pipe(createGunzip()),
    crlfDelay: Infinity,
  });
  for await (const line of rl) {
    if (line.trim()) yield JSON.parse(line);
  }
}
