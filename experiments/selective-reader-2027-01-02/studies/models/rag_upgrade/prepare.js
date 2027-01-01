// Build listwise training arrays using the deployed text processing code.
// Usage: node prepare.js path/to/train-v2.0.json path/to/output.bin
'use strict';
const fs = require('node:fs');
const {createHash} = require('node:crypto');
const reader = require('../../../web/models/rag-engine.js');
const digests = {
  train: '68dcfbb971bd3e96d5b46c7177b16c1a4e7d4bdef19fb204502738552dede002',
  dev: '80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8'
};

function run(path, split, consume) {
  const raw = fs.readFileSync(path);
  if (createHash('sha256').update(raw).digest('hex') !== digests[split]) {
    throw new Error('Unexpected SQuAD ' + split + ' checksum');
  }
  const articles = JSON.parse(raw.toString()).data;
  for (let a = 0; a < articles.length; a++) {
    const paragraphs = articles[a].paragraphs;
    for (let start = 0; start < paragraphs.length; start += 12) {
      const docs = paragraphs.slice(start, start + 12);
      const index = reader.prepare(docs.map(p => p.context));
      docs.forEach(({context, qas}, doc) => {
        for (const qa of qas) {
          const answers = qa.answers.map(answer => {
            // SQuAD offsets count code points. JavaScript uses UTF-16 units.
            const offset = /[\uD800-\uDBFF]/.test(context)
              ? Array.from(context).slice(0, answer.answer_start).join('').length
              : answer.answer_start;
            if (!context.startsWith(answer.text, offset)) throw new Error('Offset mismatch ' + qa.id);
            return [offset, offset + answer.text.length];
          });
          const hit = row => row && row.doc === doc &&
            answers.some(([x, y]) => row.start <= x && y <= row.end);
          consume(index, qa, hit, a);
        }
      });
    }
  }
}

if (require.main === module) {
  const fd = fs.openSync(process.argv[3], 'w');
  let count = 0;
  run(process.argv[2], 'train', (index, qa, hit, article) => {
    const {rows} = reader.candidates(index, qa.question);
    const values = new Float32Array(4 + 12 * 22);
    values.set([article, +qa.is_impossible, rows.length, rows.findIndex(hit)]);
    rows.forEach((row, i) => {
      if (row.features.length !== 22 || !row.features.every(Number.isFinite)) throw Error('Bad feature');
      values.set(row.features, 4 + 22 * i);
    });
    fs.writeSync(fd, values);
    if (++count % 20000 === 0) console.log('Questions processed', count);
  });
  fs.closeSync(fd);
  console.log('Training records', count);
}
module.exports = run;
