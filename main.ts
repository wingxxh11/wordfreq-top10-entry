// Fastest Top-10 Word Frequency Sprint in Node.
//
// Reads the single test file from the input directory (MAKEFUN_INPUT_DIR,
// falling back to /input), counts its lowercase a-z words, and writes the
// ten most frequent words to the output directory as "<word> <count>"
// lines, count descending, ties in ascending lexicographic order.
//
// Method: one pass over the raw bytes. Words of up to nine letters are
// packed into a single number (five bits per letter, left-aligned, plus
// the length in the low four bits) and counted in a custom open-addressing
// hash table over typed arrays, so the common case allocates no strings
// at all. Because the packing is left-aligned with zero padding, numeric
// key order is exactly lexicographic word order, which makes the final
// top-ten selection a scan that compares counts and keys only; only the
// winning words are ever decoded back to strings. Longer words (the tests
// hold words up to 3,000 letters) are counted in a Map keyed by the word
// itself, so hash collisions can never merge distinct words. If a sample
// of the file shows very long words on average, a regular-expression scan
// in native code beats the byte loop, so that path counts with a Map
// instead; both paths are exact and produce identical output.

import { readFileSync, writeFileSync, readdirSync, mkdirSync } from "node:fs";

const inputDir = process.env.MAKEFUN_INPUT_DIR || "/input";
const outputDir = process.env.MAKEFUN_OUTPUT_DIR || "/output";

// The input directory holds exactly one "<id>.in" file.
let inputName = "";
for (const name of readdirSync(inputDir)) {
  if (name.endsWith(".in")) {
    inputName = name;
    break;
  }
}
const buf = readFileSync(inputDir + "/" + inputName);

// Insert [word, count] into the best list (count desc, word asc), cap 10.
function consider(best, word, count) {
  if (best.length === 10) {
    const last = best[9];
    if (count < last[1] || (count === last[1] && word > last[0])) return;
  }
  let i = best.length;
  while (
    i > 0 &&
    (best[i - 1][1] < count ||
      (best[i - 1][1] === count && best[i - 1][0] > word))
  ) {
    i--;
  }
  best.splice(i, 0, [word, count]);
  if (best.length > 10) best.length = 10;
}

// Native regex scan + Map: best when words are very long.
function countWithRegex() {
  const words = buf.toString("latin1").match(/[a-z]+/g) || [];
  const map = new Map();
  for (let i = 0; i < words.length; i++) {
    const w = words[i];
    map.set(w, (map.get(w) | 0) + 1);
  }
  const best = [];
  for (const [w, c] of map) consider(best, w, c);
  return best;
}

// Byte scan + packed-key hash table: best for ordinary word lengths.
function countWithTable() {
  const n = buf.length;
  // Size the table from the file: distinct words are at most ~n/4, and a
  // load factor under 0.7 keeps probing short. Grow if ever needed.
  let cap = 1 << 14;
  while (cap < n / 10 && cap < 1 << 19) cap *= 2;
  let mask = cap - 1;
  let size = 0;
  let keys = new Float64Array(cap);
  let counts = new Int32Array(cap);
  let used = new Int32Array(cap); // occupied slots, for the final scan
  const longMap = new Map();
  // Multiplier that left-aligns a packed word of each length, times 16
  // to leave the low four bits for the length itself.
  const align = [];
  for (let l = 0; l <= 9; l++) align.push(2 ** (5 * (9 - l)) * 16);

  let i = 0;
  while (i < n) {
    while (i < n && buf[i] <= 32) i++; // skip whitespace (space/tab/CR/LF)
    if (i >= n) break;
    const start = i;
    let packed = 0;
    let len = 0;
    while (i < n && buf[i] > 32) {
      if (len < 9) packed = packed * 32 + (buf[i] - 96);
      len++;
      i++;
    }
    if (len > 9) {
      const w = buf.toString("latin1", start, i);
      longMap.set(w, (longMap.get(w) | 0) + 1);
      continue;
    }
    const key = packed * align[len] + len;
    let h =
      Math.imul((key | 0) ^ ((key / 4294967296) | 0), 2654435761) & mask;
    for (;;) {
      const k = keys[h];
      if (k === key) {
        counts[h]++;
        break;
      }
      if (k === 0) {
        keys[h] = key;
        counts[h] = 1;
        used[size] = h;
        size++;
        if (size * 10 > cap * 7) {
          // Grow: rehash every occupied slot into a table twice as big.
          const oldKeys = keys;
          const oldCounts = counts;
          cap *= 2;
          mask = cap - 1;
          keys = new Float64Array(cap);
          counts = new Int32Array(cap);
          used = new Int32Array(cap);
          let u = 0;
          for (let j = 0; j < oldKeys.length; j++) {
            const kk = oldKeys[j];
            if (kk === 0) continue;
            let hh =
              Math.imul((kk | 0) ^ ((kk / 4294967296) | 0), 2654435761) &
              mask;
            while (keys[hh] !== 0) hh = (hh + 1) & mask;
            keys[hh] = kk;
            counts[hh] = oldCounts[j];
            used[u++] = hh;
          }
        }
        break;
      }
      h = (h + 1) & mask;
    }
  }

  // Top ten among packed keys: numeric key order is lexicographic order.
  const bestKeys = [];
  const bestCounts = [];
  let worstCount = -1; // count of the current 10th word, once full
  let worstKey = 0;
  for (let j = 0; j < size; j++) {
    const slot = used[j];
    const c = counts[slot];
    if (c < worstCount) continue;
    const k = keys[slot];
    if (bestKeys.length === 10 && c === worstCount && k > worstKey) continue;
    let p = bestKeys.length;
    while (
      p > 0 &&
      (bestCounts[p - 1] < c ||
        (bestCounts[p - 1] === c && bestKeys[p - 1] > k))
    ) {
      p--;
    }
    bestKeys.splice(p, 0, k);
    bestCounts.splice(p, 0, c);
    if (bestKeys.length > 10) {
      bestKeys.length = 10;
      bestCounts.length = 10;
    }
    if (bestKeys.length === 10) {
      worstCount = bestCounts[9];
      worstKey = bestKeys[9];
    }
  }

  // Decode the winning packed keys back into words.
  const best = bestKeys.map((key, idx) => {
    const len = key % 16;
    let p = Math.floor(key / 16);
    const codes = new Array(len);
    for (let j = 8; j >= 0; j--) {
      const letter = p % 32;
      p = Math.floor(p / 32);
      if (j < len) codes[j] = 96 + letter;
    }
    return [String.fromCharCode(...codes), bestCounts[idx]];
  });

  // Merge in the long words counted in the Map.
  for (const [w, c] of longMap) consider(best, w, c);
  return best;
}

// Dispatch on the average word length in a small sample. Both paths are
// exact; this only chooses the faster one for the shape of this file.
let useRegex = false;
if (buf.length > 65536) {
  const sampleEnd = 16384;
  let sampleWords = 0;
  let inWord = false;
  for (let i = 0; i < sampleEnd; i++) {
    const isLetter = buf[i] > 32;
    if (isLetter && !inWord) sampleWords++;
    inWord = isLetter;
  }
  useRegex = sampleWords > 0 && sampleEnd / sampleWords > 15;
}
const best = useRegex ? countWithRegex() : countWithTable();

const outName = inputName.slice(0, -3) + ".out";
const text = best.map(([w, c]) => w + " " + c).join("\n");
try {
  writeFileSync(outputDir + "/" + outName, text ? text + "\n" : "");
} catch {
  mkdirSync(outputDir, { recursive: true });
  writeFileSync(outputDir + "/" + outName, text ? text + "\n" : "");
}
