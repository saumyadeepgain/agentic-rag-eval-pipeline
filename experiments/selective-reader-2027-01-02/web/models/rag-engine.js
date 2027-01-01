'use strict';

// The training exporter, benchmark and UI all use this module. It takes plain
// text and model parameters. No DOM, network or persistent storage is needed.
const EvidenceReader = (() => {
  const stop = new Set(('a an the as to of for from and or but with by it are am is be was were been that ' +
    'would should could can will at into in on which who whose what why when where how many much there ' +
    'did does do we i me my your you they these this those any about tell has have had give please').split(' '));

  function terms(text) {
    const parsed = text.toLowerCase().match(/[\p{L}\p{N}]+/gu) || [];
    return parsed.filter(x => !stop.has(x))
      .map(x => x.length > 4 && !x.endsWith('ss') ? x.replace(/s$/, '') : x);
  }

  function* sentences(text) {
    // Keep UTF-16 offsets into the unmodified source. Hard line breaks
    // separate table rows. Split exceptionally long runs at word boundaries.
    const breaks = /(?:[.!?]["'’”)]*(?=\s)|\r?\n+)/g;
    let start = 0;
    function* parts(end) {
      const source = text.slice(start, end);
      for (const part of source.matchAll(/\S+(?:[^\S\r\n]+\S+){0,95}/g)) {
        const from = start + part.index;
        yield {start: from, end: from + part[0].length, text: part[0]};
      }
    }
    for (const match of text.matchAll(breaks)) {
      if (match[0] === '.' && /\b(?:[A-Z]|Mr|Mrs|Dr|Ms|Prof|St|Jr|Sr|vs|e\.g|i\.e)$/u.test(
        text.slice(Math.max(0, match.index - 6), match.index))) continue;
      const end = match.index + match[0].length;
      yield* parts(end);
      start = end;
    }
    yield* parts(text.length);
  }

  function bag(words) {
    const counts = new Map();
    for (const w of words) counts.set(w, (counts.get(w) || 0) + 1);
    return counts;
  }

  function index(entries) {
    const frequency = new Map();
    let length = 0;
    for (const e of entries) {
      length += e.words.length;
      e.freq = bag(e.words);
      for (const t of e.freq.keys()) frequency.set(t, (frequency.get(t) || 0) + 1);
    }
    const mean = length / entries.length || 1;
    for (const e of entries) e.norm = 1.2 * (0.25 + 0.75 * e.words.length / mean);
    return {
      entries,
      weights(query) {
        const idf = new Map();
        for (const t of query) {
          const df = frequency.get(t) || 0;
          idf.set(t, Math.log((entries.length + 1) / (df + 0.5)));
        }
        return idf;
      }
    };
  }

  function prepare(sources) {
    const pieces = [];
    const docs = sources.map((text, doc) => {
      const words = [];
      for (const span of sentences(text)) {
        const tokens = terms(span.text);
        if (!tokens.length) continue;
        words.push(...tokens);
        pieces.push({...span, doc, words: tokens});
      }
      return {doc, words};
    });
    return {documents: index(docs), sentences: index(pieces)};
  }

  function scoreIndex(idx, query) {
    const idf = idx.weights(query);
    const total = [...idf.values()].reduce((a, b) => a + b, 0);
    const results = [];
    for (const e of idx.entries) {
      let score = 0, matched = 0, mass = 0;
      for (const [t, w] of idf) {
        const f = e.freq.get(t);
        if (!f) continue;
        matched++;
        mass += w;
        score += w * f * 2.2 / (f + e.norm);
      }
      if (matched) results.push({e, score, matched, coverage: mass / total, bm25: score / total});
    }
    results.sort((a, b) => b.score - a.score);
    return results;
  }

  function candidates(corpus, question) {
    const sequence = terms(question);
    const query = new Set(sequence);
    if (!query.size) return {rows: [], documents: [], terms: 0};
    const documents = scoreIndex(corpus.documents, query);
    const docs = new Map(documents.map(x => [x.e.doc, x]));
    const shortlist = scoreIndex(corpus.sentences, query).slice(0, 12);
    const number = /\b(how (many|much|long|old)|amount|percent(age)?|rate|number|count|total|ratio|price|cost|year|date|when)\b/i.test(question);
    const time = /\b(when|year|date)\b/i.test(question);
    const person = /\b(who|whom|whose)\b/i.test(question);
    const place = /\b(where|city|country|location)\b/i.test(question);
    const pairs = new Set(sequence.slice(1).map((v, i) => sequence[i] + ' ' + v));
    const rows = shortlist.map(row => {
      const {words, text, start, end, doc} = row.e;
      const d = docs.get(doc);
      const bigrams = new Set();
      let first = -1, last = -1;
      for (let i = 0; i < words.length; i++) {
        if (!query.has(words[i])) continue;
        const pair = words[i - 1] + ' ' + words[i];
        if (pairs.has(pair)) bigrams.add(pair);
        if (first === -1) first = i;
        last = i;
      }
      const numeric = /\d|\b(one|two|three|four|five|six|seven|eight|nine|ten|hundred|thousand|million|billion)\b/i.test(text);
      const date = /\b([12]\d{3}s?|january|february|march|april|may|june|july|august|september|october|november|december)\b/i.test(text);
      const capital = /\s[A-Z][a-z]+/.test(text);
      const features = [
        row.coverage, row.matched / query.size, row.bm25, row.score / shortlist[0].score,
        d.coverage, d.matched / query.size, d.bm25, d.score / documents[0].score,
        row.matched / words.length, row.matched / (last - first + 1),
        bigrams.size / Math.max(1, pairs.size), Math.min(1, query.size / 10),
        Math.log1p(words.length) / 4, Math.min(1, row.matched / 6),
        +number, +numeric, +time, +date, +person, +place, +capital, +text.endsWith('?')
      ];
      return {doc, start, end, text, features, lexical: row.score};
    });
    return {rows, documents: documents.map(x => x.e.doc), terms: query.size};
  }

  function predict(features, layers) {
    let input = features;
    for (const {weight, bias} of layers) {
      const output = weight.map((row, i) => {
        let sum = bias[i];
        for (let j = 0; j < input.length; j++) sum += input[j] * row[j];
        return row.length && weight.length > 1 ? Math.max(0, sum) : sum;
      });
      input = output;
    }
    return input[0];
  }

  function search(corpus, question, model) {
    const result = candidates(corpus, question);
    for (const r of result.rows) r.score = predict(r.features, model.layers);
    result.rows.sort((a, b) => b.score - a.score);
    const best = result.rows[0];
    result.answer = best && best.score >= model.threshold ? best : null;
    return result;
  }

  return {prepare, candidates, predict, search};
})();
if (typeof module !== 'undefined') module.exports = EvidenceReader;
