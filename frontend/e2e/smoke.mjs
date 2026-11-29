import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { chromium } from 'playwright'

const BASE = 'http://127.0.0.1:5173'
const TINY_PNG = 'iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAIAAAD8GO2jAAAAOklEQVR4nO3RsREAMAjDQJOpU6dm6IwgGjr9AOZO1H2dTWd1PR4Y8AfIRMhEyETIRMhEyETIRMhEIR8G7AHGKHh+GAAAAABJRU5ErkJggg=='
const browser = await chromium.launch({ headless: true })
const errors = []

const apiSource = readFileSync(new URL('../src/api.ts', import.meta.url), 'utf8')
const appendedFields = [...apiSource.matchAll(/form\.append\('([^']+)'/g)].map((match) => match[1])
assert.deepEqual(appendedFields, ['bed', 'bath', 'city_id', 'sqft', 'image'])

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
    await page.waitForFunction(() => document.querySelectorAll('#city option').length === 400)

    const cityIds = await page.locator('#city option').evaluateAll((options) =>
      options.map((option) => option.value).filter(Boolean).map(Number))
    assert.equal(new Set(cityIds).size, 399)
    assert.match(await page.locator('#city option[value="42"]').innerText(), /Blythe, CA/)

    let analyzeCount = 0
    let analyzeBody = ''
    page.on('request', (request) => {
      if (request.url().endsWith('/api/analyze')) {
        analyzeCount += 1
        // Playwright cannot read multipart bodies that include a file part, so
        // the no-image submission below carries the payload assertions.
        analyzeBody = request.postDataBuffer()?.toString('utf8') ?? ''
      }
    })

    // Missing city must never be replaced by an arbitrary ID.
    assert.equal(await page.locator('#city').evaluate((el) => el.validity.valueMissing), true)
    await page.click('button[type=submit]')
    await page.waitForTimeout(200)
    assert.equal(analyzeCount, 0, 'missing city must not submit')

    // Invalid numeric input is rejected locally, with no request and no guessed value.
    await page.fill('#bed', '0')
    await page.selectOption('#city', '42')
    await page.click('button[type=submit]')
    await page.waitForTimeout(200)
    assert.equal(analyzeCount, 0, 'invalid bedrooms must not submit')
    assert.equal(await page.locator('#bed').evaluate((el) => el.validity.rangeUnderflow), true)

    await page.fill('#bed', '4')
    await page.fill('#bath', '3')
    await page.selectOption('#city', '42')
    await page.fill('#sqft', '1800')
    await page.click('button[type=submit]')
    await page.waitForSelector('.result-verdict', { timeout: 15000 })

    assert.equal(analyzeCount, 1)
    for (const field of ['bed', 'bath', 'city_id', 'sqft']) {
      assert.match(analyzeBody, new RegExp(`name="${field}"`), `missing form field ${field}`)
    }
    for (const invented of ['image_id', 'price', 'age', 'garage', 'floor', 'wilaya']) {
      assert.ok(!analyzeBody.includes(`name="${invented}"`), `unexpected form field ${invented}`)
    }
    assert.match(analyzeBody, /name="bed"\r?\n\r?\n4/)
    assert.match(analyzeBody, /name="bath"\r?\n\r?\n3/)
    assert.match(analyzeBody, /name="city_id"\r?\n\r?\n42/)
    assert.match(analyzeBody, /name="sqft"\r?\n\r?\n1800/)

    const verdict = await page.locator('.result-verdict').innerText()
    const conf = await page.locator('.result-confidence').innerText()
    const probs = await page.locator('.prob-row').count()
    console.log(`  analysis: verdict="${verdict}" confidence="${conf}" probRows=${probs}`)
    if (!['low', 'average', 'high'].includes(verdict.trim().toLowerCase())) errors.push('Unexpected verdict')
    if (probs !== 3) errors.push('Expected 3 probability rows')

    // Square footage is optional: omitting it must not invent a value or a price.
    await page.fill('#sqft', '')
    await page.click('button[type=submit]')
    await page.waitForSelector('.warning-list li', { timeout: 15000 })
    assert.equal(analyzeCount, 2)
    assert.ok(!analyzeBody.includes('name="sqft"'), 'missing sqft must not be submitted')
    assert.match(await page.locator('.warning-list').innerText(), /Square footage is required/)
    assert.equal(await page.locator('.price-value').count(), 0)

    // A real photo still reaches the image model; price then uses e0 probabilities.
    await page.fill('#sqft', '1800')
    await page.setInputFiles('#image-input', {
      name: 'house.png',
      mimeType: 'image/png',
      buffer: Buffer.from(TINY_PNG, 'base64'),
    })
    assert.equal(await page.locator('#image-input').evaluate((el) => el.files.length), 1)
    await page.click('button[type=submit]')
    await page.waitForSelector('.image-summary', { timeout: 15000 })
    assert.equal(analyzeCount, 3)
    console.log(`  image: ${await page.locator('.image-summary').innerText()}`)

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

try {
  await check('desktop', { width: 1440, height: 900 })
  await check('mobile', { width: 390, height: 844 }, 2)
} finally {
  await browser.close()
}

if (errors.length) {
  console.error('\nERRORS:')
  errors.forEach((e) => console.error(' - ' + e))
  process.exit(1)
}
console.log('\nUI checks passed')
