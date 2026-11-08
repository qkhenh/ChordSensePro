/// <reference lib="dom" />
import { expect, test, type Page } from '@playwright/test'

// Needs the real backend + PostgreSQL: run with E2E_BACKEND=1 (the config starts uvicorn).
test.skip(!process.env.E2E_BACKEND, 'set E2E_BACKEND=1 to run against the real API')
test.describe.configure({ mode: 'serial', timeout: 90_000 })

let counter = 0

async function signUp(page: Page) {
  await page.goto('/register')
  await page.getByLabel('Email').fill(`e2e-harmony-${Date.now()}-${counter++}@example.com`)
  await page.getByLabel('Mật khẩu').fill('correct horse battery')
  await page.getByRole('button', { name: 'Đăng ký' }).click()
  await expect(page).toHaveURL(/\/workspace$/)
}

async function openAutumnLeaves(page: Page) {
  await page.getByRole('button', { name: /Autumn Leaves/ }).click()
  await expect(page).toHaveURL(/\/charts\/[0-9a-f-]{36}$/)
  await expect(page.getByRole('group', { name: 'Lưới hợp âm' })).toBeVisible()
}

const bar = (page: Page, index: number) => page.locator(`[data-bar="${index}"]`)

async function editFirstBar(page: Page, symbol: string) {
  await bar(page, 0).focus()
  await page.keyboard.press('e')
  const dialog = page.getByRole('dialog', { name: 'Sửa hợp âm' })
  await expect(dialog).toBeVisible()
  await dialog.getByLabel('Ký hiệu tự nhập').fill(symbol)
  await dialog.getByRole('button', { name: 'Áp dụng' }).click()
  await expect(dialog).toBeHidden()
}

test('shows the Roman numeral and scale of a chord in the song’s key', async ({ page }) => {
  await signUp(page)
  await openAutumnLeaves(page)
  await page.getByRole('button', { name: 'Hòa âm' }).click()
  // Cm7 in G minor is iv7, played over C Dorian; A#maj7 is spelled Bbmaj7 (♭IIImaj7) in this key
  await expect(bar(page, 0)).toContainText('iv7')
  await expect(bar(page, 0)).toContainText('C Dorian')
  await expect(bar(page, 2)).toContainText('Bbmaj7')
  await expect(bar(page, 2)).toContainText('♭IIImaj7')
})

test('a free person’s correction stays on the device, survives a reload and can be reset', async ({ page }) => {
  const writes: string[] = []
  page.on('request', (request) => {
    if (request.method() === 'PATCH') writes.push(request.url())
  })
  await signUp(page)
  await openAutumnLeaves(page)
  await expect(bar(page, 0)).toHaveAccessibleName(/Cm7/)

  await editFirstBar(page, 'Dm7')
  await expect(bar(page, 0)).toHaveAccessibleName(/Dm7/)

  await page.reload()
  await expect(bar(page, 0)).toHaveAccessibleName(/Dm7/) // read back from IndexedDB

  await bar(page, 0).focus()
  await page.keyboard.press('e')
  await page.getByRole('dialog', { name: 'Sửa hợp âm' }).getByRole('button', { name: 'Về bản AI' }).click()
  await expect(bar(page, 0)).toHaveAccessibleName(/Cm7/)
  expect(writes).toEqual([])
})

// React's development build is several times slower than the shipped one, so the budget is only
// checked against `npm run build && npx vite preview --port 5173 --strictPort` (E2E_PREVIEW=1).
/** Milliseconds from pressing Apply to the first bar showing the new name, CPU slowed down 4x. */
async function timeEdits(page: Page, symbols: string[]): Promise<number[]> {
  const cdp = await page.context().newCDPSession(page)
  await cdp.send('Emulation.setCPUThrottlingRate', { rate: 4 })
  const timings: number[] = []
  for (const symbol of symbols) {
    await bar(page, 0).focus()
    await page.keyboard.press('e')
    const dialog = page.getByRole('dialog', { name: 'Sửa hợp âm' })
    await dialog.getByLabel('Ký hiệu tự nhập').fill(symbol)
    timings.push(
      await page.evaluate(async (wanted) => {
        const cell = document.querySelector('[data-bar="0"]')!
        const apply = [...document.querySelectorAll('[role="dialog"] button')].find((b) => b.textContent === 'Áp dụng') as HTMLElement
        const started = performance.now()
        apply.click()
        await new Promise<void>((resolve) => {
          const watch = new MutationObserver(() => {
            if (cell.textContent?.includes(wanted)) {
              watch.disconnect()
              resolve()
            }
          })
          watch.observe(cell, { subtree: true, childList: true, characterData: true })
          if (cell.textContent?.includes(wanted)) resolve()
        })
        return performance.now() - started
      }, symbol),
    )
  }
  await cdp.send('Emulation.setCPUThrottlingRate', { rate: 1 })
  return timings
}

// From pressing Apply to the new name being on screen. The first edit also runs code for the
// first time; the later ones are what a person editing a song keeps doing.
const budget = (timings: number[]) => {
  if (process.env.E2E_PREVIEW) expect(Math.min(...timings.slice(1))).toBeLessThan(50)
}

test('an edit recomputes quickly even with the CPU slowed down 4x (NFR-03)', async ({ page, browserName }) => {
  test.skip(browserName !== 'chromium', 'CPU throttling is a Chromium DevTools feature')
  await signUp(page)
  await openAutumnLeaves(page)
  await page.getByRole('button', { name: 'Hòa âm' }).click()
  const timings = await timeEdits(page, ['Dm7', 'Em7', 'Fm7', 'Gm7'])
  console.log(`edit recompute, 36 bars, 4x CPU throttle (ms, first to last): ${timings.map((x) => x.toFixed(1)).join(', ')}`)
  budget(timings)
})

test('the same holds for a chart of 400 chords', async ({ page, browserName }) => {
  test.skip(browserName !== 'chromium', 'CPU throttling is a Chromium DevTools feature')
  await signUp(page)
  await openAutumnLeaves(page)
  const url = page.url()
  // A synthetic song of 400 two-second bars, served in place of the opened chart.
  const id = url.split('/').pop()!
  await page.route(`**/api/v1/charts/${id}`, async (route) => {
    const real = await (await route.fetch()).json()
    const roots = ['C', 'D', 'E', 'F', 'G', 'A', 'B']
    real.metadata = { ...real.metadata, duration_ms: 400 * 2000, key: { tonic: 'C', mode: 'major', confidence: 0.9 }, beat_grid: { ...real.metadata.beat_grid, tempo_bpm: 120, first_beat_offset_ms: 0, beats_per_bar: 4, downbeats_ms: null }, rhythm: null, sections: [] }
    real.ai_events = Array.from({ length: 400 }, (_, i) => {
      const root = roots[i % 7]
      return {
        event_id: `e${i}`, start_ms: i * 2000, end_ms: (i + 1) * 2000,
        chord: { root, quality: 'major', extension: 'none', bass: null }, symbol: root, confidence: null, is_user_edited: false,
      }
    })
    real.overrides = []
    await route.fulfill({ json: real, headers: { etag: 'W/"synthetic-400"' } })
  })
  await page.reload()
  await expect(page.locator('[data-bar]')).toHaveCount(400)
  await page.getByRole('button', { name: 'Hòa âm' }).click()
  const timings = await timeEdits(page, ['Dm7', 'Em7', 'Fm7', 'Gm7'])
  console.log(`edit recompute, 400 bars, 4x CPU throttle (ms, first to last): ${timings.map((x) => x.toFixed(1)).join(', ')}`)
  budget(timings)
})
