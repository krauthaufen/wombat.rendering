// node probe.cjs <cdpPort>  — prints GPU identity of the browser behind the forwarded CDP port
const puppeteer = require('/home/schorsch/.headed-chrome/node_modules/puppeteer-core');
(async () => {
  const b = await puppeteer.connect({ browserURL: `http://127.0.0.1:${process.argv[2]}` });
  const p = await b.newPage();
  await p.goto(`http://localhost:${process.argv[3] || 8765}/index.html`);
  console.log(JSON.stringify(await p.evaluate(() => window.probe()), null, 1));
  await p.close(); b.disconnect();
})().catch(e => { console.error(String(e)); process.exit(1); });
