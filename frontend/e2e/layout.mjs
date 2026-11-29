import { chromium } from 'playwright'

const browser = await chromium.launch({ headless: true })
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } })
await page.goto('http://127.0.0.1:5173', { waitUntil: 'networkidle' })
await page.waitForTimeout(800)

const checks = await page.evaluate(() => {
  const out = {}
  const hero = document.querySelector('.hero')
  const heroGrid = document.querySelector('.hero-grid')
  const nav = document.querySelector('.nav')
  const analyzer = document.querySelector('.analyzer-grid')
  const cards = document.querySelectorAll('.metric-card')
  out.heroPadding = getComputedStyle(hero).paddingTop
  out.heroGridCols = getComputedStyle(heroGrid).gridTemplateColumns
  out.navSticky = getComputedStyle(nav).position
  out.analyzerCols = getComputedStyle(analyzer).gridTemplateColumns
  out.metricGridCols = getComputedStyle(document.querySelector('.metric-grid')).gridTemplateColumns
  out.metricCards = cards.length
  out.fonts = getComputedStyle(document.body).fontFamily
  out.accentColor = getComputedStyle(document.documentElement).getPropertyValue('--accent').trim()
  out.bodyBg = getComputedStyle(document.body).backgroundColor
  // scroll reveal: elements should become visible after scroll
  const lim = document.querySelector('.limitations')
  out.limitationsBefore = lim ? getComputedStyle(lim.parentElement).opacity : 'n/a'
  return out
})
console.log('desktop computed:', JSON.stringify(checks, null, 2))

// check scroll reveal on a section
await page.locator('#methodology').scrollIntoViewIfNeeded()
await page.waitForTimeout(900)
const revealed = await page.evaluate(() => {
  const cards = [...document.querySelectorAll('.metric-card')]
  return cards.map((c) => getComputedStyle(c.parentElement).opacity)
})
console.log('revealed opacities:', revealed)

// mobile layout
await page.setViewportSize({ width: 390, height: 844 })
await page.waitForTimeout(400)
const mobile = await page.evaluate(() => ({
  heroGridCols: getComputedStyle(document.querySelector('.hero-grid')).gridTemplateColumns,
  analyzerCols: getComputedStyle(document.querySelector('.analyzer-grid')).gridTemplateColumns,
  metricGridCols: getComputedStyle(document.querySelector('.metric-grid')).gridTemplateColumns,
  navLinksHidden: getComputedStyle(document.querySelector('.nav-links')).display,
  overflow: document.documentElement.scrollWidth > window.innerWidth + 1,
}))
console.log('mobile computed:', JSON.stringify(mobile, null, 2))

await browser.close()
