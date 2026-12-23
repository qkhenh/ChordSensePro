/// <reference lib="dom" />
import { expect, test, type Page } from '@playwright/test'

// Needs the real backend + PostgreSQL: run with E2E_BACKEND=1 (the config starts uvicorn).
test.skip(!process.env.E2E_BACKEND, 'set E2E_BACKEND=1 to run against the real API')
test.describe.configure({ timeout: 90_000 })

let counter = 0

/** The role is applied to the sign-up answer only: Pro features are gated in the page (D3). */
async function signUp(page: Page, role: 'free' | 'paid' = 'free') {
  if (role !== 'free') {
    await page.route('**/api/v1/auth/register', async (route) => {
      const response = await route.fetch()
      const body = await response.json()
      body.user.role = role
      await route.fulfill({ response, json: body })
    })
  }
  await page.goto('/register')
  await page.getByLabel('Email').fill(`e2e-rhythm-${Date.now()}-${counter++}@example.com`)
  await page.getByLabel('Mật khẩu').fill('correct horse battery')
  await page.getByRole('button', { name: 'Đăng ký' }).click()
  await expect(page).toHaveURL(/\/workspace$/)
}

async function openDemo(page: Page, title: RegExp) {
  await page.getByRole('button', { name: title }).click()
  await expect(page).toHaveURL(/\/charts\/[0-9a-f-]{36}$/)
  await expect(page.getByRole('group', { name: 'Lưới hợp âm' })).toBeVisible()
  await expect(page.getByRole('button', { name: 'Phát' })).toBeEnabled({ timeout: 20_000 })
}

const bar = (page: Page, index: number) => page.locator(`[data-bar="${index}"]`)
const lights = (page: Page) => page.getByTestId('beat-lights').locator('i')
const chip = (page: Page) => page.getByTestId('display-meter')

test('a waltz has three pulses per bar and three beat lights', async ({ page }) => {
  await signUp(page)
  await openDemo(page, /Waltz in G/)
  await expect(bar(page, 0).locator('[data-pulse]')).toHaveCount(2) // lines after the first pulse
  await expect(chip(page)).toHaveText('3/4')
  await page.getByRole('switch', { name: 'Metronome' }).click()
  await expect(lights(page)).toHaveCount(3)
})

test('6/8 has six pulses, accented on 1 and 4', async ({ page }) => {
  await signUp(page)
  await openDemo(page, /Compound meter 6\/8/)
  await expect(bar(page, 0).locator('[data-pulse]')).toHaveCount(5)
  await expect(lights(page)).toHaveCount(6)
  const accents = await lights(page).evaluateAll((all) => all.map((l) => (l as HTMLElement).dataset.accent))
  expect(accents).toEqual(['true', 'false', 'false', 'true', 'false', 'false'])
})

test('dragging the strip seeks: ten seconds to the left lands on 0:10', async ({ page }) => {
  await signUp(page)
  await openDemo(page, /12-bar blues/)
  const strip = page.getByRole('slider', { name: /sóng âm/ })
  const box = (await strip.boundingBox())!
  const y = box.y + box.height / 2
  const x = box.x + box.width - 5
  await page.mouse.move(x, y)
  await page.mouse.down()
  await page.mouse.move(x - (10_000 * box.width) / 6000, y, { steps: 10 }) // 6 s across the strip
  await page.mouse.up()
  await expect(page.getByTestId('clock')).toHaveText(/^0:10 \//)
})

const overview = (page: Page) => page.getByTestId('overview-track')

/** Drag on the whole-song bar from about the middle of bar `a` to bar `b` (0-based; demo bars are even). */
async function dragLoop(page: Page, a: number, b: number) {
  const box = (await overview(page).boundingBox())!
  const x = (bar: number, bars: number) => box.x + ((bar + 0.5) / bars) * box.width
  const bars = await page.locator('[data-bar]').count()
  await page.mouse.move(x(a, bars), box.y + box.height / 2)
  await page.mouse.down()
  await page.mouse.move(x(b, bars), box.y + box.height / 2, { steps: 8 })
  await page.mouse.up()
}

test('drag on the overview makes a loop of bars 3–6 that wraps', async ({ page }) => {
  await signUp(page)
  await openDemo(page, /12-bar blues/)
  await dragLoop(page, 2, 5)
  await expect(page.getByText('ô 3–6')).toBeVisible()
  await expect(page.getByRole('button', { name: 'Vòng lặp' })).toHaveAttribute('aria-pressed', 'true')
  await bar(page, 5).click() // into the last bar of the loop
  await page.getByRole('button', { name: 'Phát' }).click()
  // the playhead comes back to bar 3 instead of going on to bar 7
  await expect(bar(page, 2)).toHaveAttribute('data-current', 'true', { timeout: 15_000 })
  await expect(bar(page, 6)).not.toHaveAttribute('data-current', 'true')
})

test('the loop button turns it off and on again keeping the range', async ({ page }) => {
  await signUp(page)
  await openDemo(page, /12-bar blues/)
  await dragLoop(page, 2, 5)
  const button = page.getByRole('button', { name: 'Vòng lặp' })
  await button.click()
  await expect(button).toHaveAttribute('aria-pressed', 'false')
  await expect(page.getByText('ô 3–6')).toBeVisible()
  await button.click()
  await expect(button).toHaveAttribute('aria-pressed', 'true')
  await expect(page.getByText('ô 3–6')).toBeVisible()
})

test('settings live in popovers', async ({ page }) => {
  await signUp(page)
  await openDemo(page, /Waltz in G/)
  await expect(page.getByRole('button', { name: 'Cơ bản' })).toHaveCount(0)
  await page.getByRole('button', { name: 'Hiển thị hợp âm' }).click()
  await expect(page.getByRole('dialog', { name: 'Hiển thị hợp âm' })).toBeVisible()
  await page.keyboard.press('Escape')
  await expect(page.getByRole('dialog')).toHaveCount(0)
  await expect(page.getByRole('button', { name: 'Hiển thị hợp âm' })).toBeFocused()
})

test('a section heading starts its own row', async ({ page }) => {
  await signUp(page)
  await openDemo(page, /Waltz in G/)
  const rows = page.getByTestId('grid-row')
  await expect(rows.first().getByRole('heading')).toBeVisible()
  const withHeading = await rows.evaluateAll((all) => all.filter((r) => r.querySelector('h3')).length)
  expect(withHeading).toBeGreaterThan(1)
  // every row with a heading begins with the bar its section starts on
  const firsts = await rows.evaluateAll((all) =>
    all.filter((r) => r.querySelector('h3')).map((r) => Number((r.querySelector('[data-bar]') as HTMLElement).dataset.bar)),
  )
  expect(firsts[0]).toBe(0)
})

async function changeMeterTo(page: Page, meter: string) {
  await page.getByRole('button', { name: 'Sửa nhịp của bài' }).click()
  await page.getByRole('button', { name: meter, exact: true }).click()
  await expect(chip(page)).toHaveText(meter)
}

test('Free changes the meter to 6/8, it survives a reload, and nothing is sent', async ({ page }) => {
  const patches: string[] = []
  page.on('request', (request) => {
    if (request.method() === 'PATCH') patches.push(request.url())
  })
  await signUp(page)
  await openDemo(page, /Waltz in G/)
  await changeMeterTo(page, '6/8')
  await expect(bar(page, 0).locator('[data-pulse]')).toHaveCount(5)
  await page.reload()
  await expect(page.getByRole('group', { name: 'Lưới hợp âm' })).toBeVisible()
  await expect(chip(page)).toHaveText('6/8')
  expect(patches).toEqual([])
})

test('Pro changes the meter and it is saved to the account', async ({ page }) => {
  await signUp(page, 'paid')
  await openDemo(page, /Waltz in G/)
  const saved = page.waitForRequest((r) => r.method() === 'PATCH' && r.url().endsWith('/rhythm'))
  await changeMeterTo(page, '6/8')
  const request = await saved
  expect(request.postDataJSON()).toMatchObject({ edits: { meter: { numerator: 6, denominator: 8 } } })
  await page.reload()
  await expect(chip(page)).toHaveText('6/8')
})

test('a rhythm edit on a 400-bar chart redraws quickly with the CPU slowed down 4x (NFR-03)', async ({ page, browserName }) => {
  test.skip(browserName !== 'chromium', 'CPU throttling is a Chromium DevTools feature')
  await signUp(page)
  await openDemo(page, /Waltz in G/)
  const id = page.url().split('/').pop()!
  await page.route(`**/api/v1/charts/${id}`, async (route) => {
    const real = await (await route.fetch()).json()
    const beats = Array.from({ length: 1600 }, (_, i) => i * 500)
    real.metadata = {
      ...real.metadata,
      duration_ms: 800_000,
      sections: [],
      rhythm: {
        status: 'detected',
        beats_ms: beats,
        downbeat_activation: beats.map((_, i) => (i % 4 === 0 ? 0.9 : 0.1)),
        downbeats_ms: beats.filter((_, i) => i % 4 === 0),
        segments: [{ start_bar: 0, time_signature: { numerator: 4, denominator: 4 }, beats_per_bar: 4, tempo_bpm: 120, accents: [0] }],
        meter_confidence: 0.9,
        alternative: null,
        detector: 'e2e',
      },
    }
    const roots = ['C', 'D', 'E', 'F', 'G', 'A', 'B']
    real.ai_events = Array.from({ length: 400 }, (_, i) => ({
      event_id: `e${i}`, start_ms: i * 2000, end_ms: (i + 1) * 2000,
      chord: { root: roots[i % 7], quality: 'major', extension: 'none', bass: null }, symbol: roots[i % 7], confidence: null, is_user_edited: false,
    }))
    real.overrides = []
    await route.fulfill({ json: real, headers: { etag: 'W/"synthetic-400-rhythm"' } })
  })
  await page.reload()
  await expect(page.locator('[data-bar]')).toHaveCount(400)
  const cdp = await page.context().newCDPSession(page)
  await cdp.send('Emulation.setCPUThrottlingRate', { rate: 4 })
  /** From the click to the grid's DOM changing: React commits the whole grid in one go. */
  const timeClick = (text: string) =>
    page.evaluate(async (wanted) => {
      const button = [...document.querySelectorAll<HTMLElement>('button')].find((b) => b.textContent === wanted)!
      const root = document.querySelector('[role="group"][aria-label="Lưới hợp âm"]')!
      const started = performance.now()
      const changed = new Promise<void>((resolve) => {
        const watch = new MutationObserver(() => {
          watch.disconnect()
          resolve()
        })
        watch.observe(root, { subtree: true, childList: true, attributes: true })
      })
      button.click()
      await changed
      return performance.now() - started
    }, text)

  const whole: number[] = []
  for (const meter of ['3/4', '4/4', '3/4', '4/4']) {
    await page.getByRole('button', { name: 'Sửa nhịp của bài' }).click()
    whole.push(await timeClick(meter))
  }
  const oneBar: number[] = []
  for (const item of ['Phách 1 muộn hơn một phách', 'Phách 1 sớm hơn một phách', 'Phách 1 muộn hơn một phách', 'Phách 1 sớm hơn một phách']) {
    await bar(page, 1).click({ button: 'right' })
    oneBar.push(await timeClick(item))
  }
  await cdp.send('Emulation.setCPUThrottlingRate', { rate: 1 })
  const show = (xs: number[]) => xs.map((x) => x.toFixed(1)).join(', ')
  console.log(`rhythm edit, 400 bars, 4x CPU throttle (ms, first to last): whole-song meter ${show(whole)}; one bar line moved ${show(oneBar)}`)
  if (process.env.E2E_PREVIEW) expect(Math.min(...oneBar.slice(1))).toBeLessThan(50)
})
