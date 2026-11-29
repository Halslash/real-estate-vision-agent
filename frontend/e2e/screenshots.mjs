import { chromium } from 'playwright'

const BASE = 'http://127.0.0.1:5173'
const OUT = '/tmp/opencode'
const browser = await chromium.launch({ headless: true })
const errors = []

async function submit(page, cityId) {
  await page.fill('#bed', '3')
  await page.fill('#bath', '2')
  await page.fill('#city', cityId)
  await page.click('button[type=submit]')
}

// Desktop — successful known-city analysis.
{
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 })
  page.on('console', (msg) => { if (msg.type() === 'error') errors.push(`desktop console: ${msg.text()}`) })
  page.on('pageerror', (err) => errors.push(`desktop pageerror: ${err.message}`))
  await page.goto(BASE, { waitUntil: 'networkidle' })
  await submit(page, '42')
  await page.waitForSelector('.result-verdict', { timeout: 10000 })
  await page.waitForTimeout(900)
  await page.screenshot({ path: `${OUT}/ui_desktop_1440x900.png`, fullPage: true })
  await page.screenshot({ path: `${OUT}/ui_desktop_viewport_1440x900.png` })
  console.log('desktop screenshots written')
  await page.close()
}

// Mobile — same flow at phone width.
{
  const page = await browser.newPage({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 1 })
  page.on('console', (msg) => { if (msg.type() === 'error') errors.push(`mobile console: ${msg.text()}`) })
  page.on('pageerror', (err) => errors.push(`mobile pageerror: ${err.message}`))
  await page.goto(BASE, { waitUntil: 'networkidle' })
  await submit(page, '42')
  await page.waitForSelector('.result-verdict', { timeout: 10000 })
  await page.waitForTimeout(900)
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth + 1)
  if (overflow) errors.push('mobile horizontal overflow')
  await page.screenshot({ path: `${OUT}/ui_mobile_390x844.png`, fullPage: true })
  await page.screenshot({ path: `${OUT}/ui_mobile_viewport_390x844.png` })
  console.log('mobile screenshots written')
  await page.close()
}

// Desktop — explicit unsupported-city warning.
{
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 })
  // The deliberate 422 for city 41 is expected; browsers log it as a console error.
  page.on('console', (msg) => {
    if (msg.type() === 'error' && !msg.text().includes('422')) errors.push(`city-error console: ${msg.text()}`)
  })
  page.on('pageerror', (err) => errors.push(`city-error pageerror: ${err.message}`))
  await page.goto(BASE, { waitUntil: 'networkidle' })
  await submit(page, '41')
  await page.waitForSelector('.city-error', { timeout: 10000 })
  const text = await page.locator('.city-error').innerText()
  const verdicts = await page.locator('.result-verdict').count()
  if (!text.includes('City 41')) errors.push('warning does not name the city')
  if (!text.includes('No prediction was produced')) errors.push('warning does not say no prediction was produced')
  if (verdicts !== 0) errors.push('a prediction was shown for an unsupported city')
  await page.screenshot({ path: `${OUT}/ui_unknown_city_warning.png`, fullPage: true })
  console.log(`unsupported-city warning shown; verdict count=${verdicts}`)
  await page.close()
}

await browser.close()
if (errors.length) {
  console.error('ERRORS:\n - ' + errors.join('\n - '))
  process.exit(1)
}
console.log('Screenshot checks passed')
