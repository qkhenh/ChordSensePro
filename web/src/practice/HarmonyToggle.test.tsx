import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { I18nProvider } from '../i18n/I18nProvider'
import { HarmonyToggle } from './HarmonyToggle'
import { useHarmonyView } from './useHarmonyView'

function Harness() {
  const view = useHarmonyView()
  return (
    <I18nProvider>
      <HarmonyToggle view={view} />
      <output data-testid="state">{`${view.style}/${view.showHarmony}`}</output>
    </I18nProvider>
  )
}

beforeEach(() => localStorage.clear())
afterEach(() => vi.restoreAllMocks())

describe('harmony view', () => {
  it('starts on pop with the harmony line off', () => {
    render(<Harness />)
    expect(screen.getByTestId('state')).toHaveTextContent('pop/false')
    expect(screen.getByRole('button', { name: 'Pop' })).toHaveAttribute('aria-pressed', 'true')
    expect(screen.getByRole('button', { name: 'Hòa âm' })).toHaveAttribute('aria-pressed', 'false')
  })

  it('remembers both choices after a reload', async () => {
    const first = render(<Harness />)
    await userEvent.click(screen.getByRole('button', { name: 'Jazz' }))
    await userEvent.click(screen.getByRole('button', { name: 'Hòa âm' }))
    first.unmount()
    render(<Harness />)
    expect(screen.getByTestId('state')).toHaveTextContent('jazz/true')
  })

  it('still works when storage is blocked', async () => {
    vi.spyOn(Storage.prototype, 'getItem').mockImplementation(() => {
      throw new Error('blocked')
    })
    vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
      throw new Error('blocked')
    })
    render(<Harness />)
    await userEvent.click(screen.getByRole('button', { name: 'Jazz' }))
    expect(screen.getByTestId('state')).toHaveTextContent('jazz/false')
  })
})
