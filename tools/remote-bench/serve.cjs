// A Firefox (Playwright's build) that a Playwright client elsewhere connects to:
//   npm i playwright@<version used by wombat.rendering> && npx playwright install firefox
//   node serve.cjs <port> [headed]
const { firefox } = require('playwright');
(async () => {
  const s = await firefox.launchServer({ headless: process.argv[3] !== 'headed', port: Number(process.argv[2]), wsPath: 'wb' });
  console.log(s.wsEndpoint());
})();
