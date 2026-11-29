import { chromium } from 'playwright'

const BASE = 'http://127.0.0.1:5173'
const OUT = '/tmp/opencode'
const browser = await chromium.launch({ headless: true })
const errors = []

async function submit(page, cityId) {
  await page.fill('#bed', '3')
  await page.fill('#bath', '2')
  await page.waitForFunction(() => document.querySelectorAll('#city option').length === 400)
  await page.selectOption('#city', cityId)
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

// Desktop — unsupported IDs are never offered as choices.
{
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 })
  page.on('console', (msg) => { if (msg.type() === 'error') errors.push(`city-vocabulary console: ${msg.text()}`) })
  page.on('pageerror', (err) => errors.push(`city-vocabulary pageerror: ${err.message}`))
  await page.goto(BASE, { waitUntil: 'networkidle' })
  await page.waitForFunction(() => document.querySelectorAll('#city option').length === 400)
  const unsupported = await page.locator('#city option[value="41"]').count()
  const supported = await page.locator('#city option[value="42"]').count()
  if (unsupported !== 0) errors.push('unsupported city 41 was offered')
  if (supported !== 1) errors.push('supported city 42 was not offered')
  await page.screenshot({ path: `${OUT}/ui_city_vocabulary.png`, fullPage: true })
  console.log(`city vocabulary: unsupported 41 offered=${unsupported}; supported 42 offered=${supported}`)
  await page.close()
}

await browser.close()
if (errors.length) {
  console.error('ERRORS:\n - ' + errors.join('\n - '))
  process.exit(1)
}
console.log('Screenshot checks passed')
