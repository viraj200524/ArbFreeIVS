// Runs the report's validator code on its embedded banks and prints pass counts per tolerance as JSON.
const fs = require('fs');
const html = fs.readFileSync(process.argv[2], 'utf8');
const src = html.slice(html.indexOf('const D='), html.lastIndexOf('</script>'));
const start = src.indexOf('/* ---------- numerics');
const end = src.indexOf('/* ---------- small chart kit');
const head = src.slice(0, src.indexOf('const $=')).replace('const D=', 'var D=').replace(', B=', ';var B=');
eval(head + src.slice(start, end).replace('const GR=', 'var GR=').replace('const CHK=', 'var CHK=').replace('function slack', 'var slack=function') + ';globalThis.ndtr=ndtr;globalThis.call=call;globalThis.GR=GR;globalThis.CHK=CHK;globalThis.slack=slack;globalThis.B=B;');
const out = {};
for (const m of ['NIFTY', 'SPY']) {
  out[m] = {};
  const G = GR[m], sz = G.nT * G.nX;
  for (const b of B[m]) {
    const a = new Float64Array(Uint8Array.from(Buffer.from(b.b64, 'base64')).buffer);
    const r = [];
    for (let s = 0; s < b.n; s++) r.push(slack(a, s * sz, G));
    out[m][b.label] = {};
    for (const t of [1e-9, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2]) {
      out[m][b.label][t] = Object.fromEntries(CHK.map(([k]) => [k, r.filter(x => x && x[k] >= -t).length]));
    }
  }
}
out.ndtr = [-8, -3, -1, -.3, 0, .2, 1, 2.5, 6].map(ndtr);
console.log(JSON.stringify(out));
