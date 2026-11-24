import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { expect, test } from '@playwright/test'

// The whole chain for real: web → API → model service (scripts/run-ai-service.ps1) → chart.
// Run with E2E_BACKEND=1 E2E_REAL_AI=1 (the config then starts the API with the ai engine).
test.skip(!process.env.E2E_REAL_AI, 'set E2E_BACKEND=1 E2E_REAL_AI=1 and start the model service')
test.describe.configure({ timeout: 240_000 })

const DEMO = fileURLToPath(new URL('../../DE/data/demo/demo-ii_v_i_c.wav', import.meta.url))

test('the real model reads the ii–V–I demo uploaded as a file', async ({ page }) => {
  await page.goto('/register')
  await page.getByLabel('Email').fill(`e2e-real-ai-${Date.now()}@example.com`)
  await page.getByLabel('Mật khẩu').fill('correct horse battery')
  await page.getByRole('button', { name: 'Đăng ký' }).click()
  await expect(page).toHaveURL(/\/workspace$/)

  await page.getByLabel(/chọn tệp/i).setInputFiles({
    name: 'Real ii-V-I.wav',
    mimeType: 'audio/wav',
    buffer: readFileSync(DEMO),
  })
  await page.getByRole('button', { name: 'Phân tích bài hát' }).click()
  await expect(page).toHaveURL(/\/charts\/[0-9a-f-]{36}$/, { timeout: 180_000 })

  const grid = page.getByRole('group', { name: 'Lưới hợp âm' })
  await expect(grid).toBeVisible()
  for (const symbol of ['Dm7', 'G7', 'Cmaj7']) await expect(grid).toContainText(symbol)
})
