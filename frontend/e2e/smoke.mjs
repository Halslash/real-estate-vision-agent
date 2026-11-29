import { chromium, devices } from 'playwright'

const BASE = 'http://127.0.0.1:5173'
const browser = await chromium.launch({ headless: true })
const errors = []

async function check(label, viewport, deviceScaleFactor = 1) {
  const context = await browser.newContext({ viewport, deviceScaleFactor })
  const page = await context.newPage()
  page.on('console', (msg) => {
    if (msg.type() === 'error') errors.push(`[${label}] console: ${msg.text()}`)
  })
  page.on('pageerror', (err) => errors.push(`[${label}] pageerror: ${err.message}`))
  await page.goto(BASE, { waitUntil: 'networkidle' })
  await page.waitForTimeout(600)

  const title = await page.title()
  const h1 = await page.locator('h1').innerText()
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth + 1)
  console.log(`${label}: title="${title}" h1="${h1.replace(/\n/g, ' ')}" overflow=${overflow}`)

  if (label === 'desktop') {
    // Fill and submit the analysis form
    await page.fill('#bed', '4')
    await page.fill('#bath', '3')
    await page.fill('#city', '42')
    await page.click('button[type=submit]')
    await page.waitForSelector('.result-verdict', { timeout: 10000 })
    const verdict = await page.locator('.result-verdict').innerText()
    const conf = await page.locator('.result-confidence').innerText()
    const probs = await page.locator('.prob-row').count()
    console.log(`  analysis: verdict="${verdict}" confidence="${conf}" probRows=${probs}`)
    if (!['low', 'average', 'high'].includes(verdict.trim().toLowerCase())) errors.push('Unexpected verdict')
    if (probs !== 3) errors.push('Expected 3 probability rows')

    // Methodology metrics loaded from API
    await page.locator('#methodology').scrollIntoViewIfNeeded()
    await page.waitForSelector('.metric-card', { timeout: 10000 })
    const cards = await page.locator('.metric-card').count()
    console.log(`  methodology: ${cards} metric cards`)
    if (cards < 4) errors.push('Too few metric cards')
    await page.screenshot({ path: '/tmp/opencode/ui_desktop.png', fullPage: true })
  } else {
    await page.screenshot({ path: `/tmp/opencode/ui_${label}.png`, fullPage: true })
  }
  await context.close()
}

await check('desktop', { width: 1440, height: 900 })
await check('mobile', { width: 390, height: 844 }, 2)

await browser.close()
if (errors.length) {
  console.error('\nERRORS:')
  errors.forEach((e) => console.error(' - ' + e))
  process.exit(1)
}
console.log('\nUI checks passed')
