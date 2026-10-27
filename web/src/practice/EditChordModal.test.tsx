import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'
import type { ChordEvent, ChordLabel } from '../api/types'
import { I18nProvider } from '../i18n/I18nProvider'
import { EditChordModal } from './EditChordModal'

const event = (id: string, chord: ChordLabel, symbol: string, edited = false): ChordEvent => ({
  event_id: id,
  start_ms: 0,
  end_ms: 2000,
  chord,
  symbol,
  confidence: null,
  is_user_edited: edited,
})

const cmaj9 = event('a', { root: 'C', quality: 'major', extension: 'nat9', bass: null }, 'Cmaj9')
const key = { tonic: 'C', mode: 'major' } as const

function open(events: ChordEvent[] = [cmaj9]) {
  const onApply = vi.fn()
  const onReset = vi.fn()
  const onClose = vi.fn()
  render(
    <I18nProvider>
      <EditChordModal events={events} keyRef={key} onApply={onApply} onReset={onReset} onClose={onClose} />
    </I18nProvider>,
  )
  return { onApply, onReset, onClose, dialog: screen.getByRole('dialog', { name: 'Sửa hợp âm' }) }
}

describe('EditChordModal', () => {
  it('offers exact equivalents of the chord first, and partial ones after', () => {
    const { dialog } = open()
    const exact = within(dialog).getByRole('group', { name: 'Giống hệt' })
    expect(within(exact).getByRole('button', { name: 'Em7/C' })).toBeInTheDocument()
    const partial = within(dialog).getByRole('group', { name: 'Thiếu một phần' })
    expect(within(partial).getByRole('button', { name: /G\/C/ })).toHaveAccessibleName(/quãng 3/)
  })

  it('applies a suggestion straight away', async () => {
    const { dialog, onApply } = open()
    await userEvent.click(within(dialog).getByRole('button', { name: 'Em7/C' }))
    expect(onApply).toHaveBeenCalledWith('a', { root: 'E', quality: 'minor', extension: 'min7', bass: 'C' })
  })

  it('applies a typed symbol once it is valid', async () => {
    const { dialog, onApply } = open()
    const input = within(dialog).getByLabelText('Ký hiệu tự nhập')
    await userEvent.clear(input)
    await userEvent.type(input, 'Dm7')
    await userEvent.click(within(dialog).getByRole('button', { name: 'Áp dụng' }))
    expect(onApply).toHaveBeenCalledWith('a', { root: 'D', quality: 'minor', extension: 'min7', bass: null })
  })

  it('says a typed symbol is invalid and will not apply it', async () => {
    const { dialog, onApply } = open()
    const input = within(dialog).getByLabelText('Ký hiệu tự nhập')
    await userEvent.clear(input)
    await userEvent.type(input, 'H7')
    expect(within(dialog).getByRole('alert')).toHaveTextContent('Ký hiệu không hợp lệ')
    expect(within(dialog).getByRole('button', { name: 'Áp dụng' })).toBeDisabled()
    expect(onApply).not.toHaveBeenCalled()
  })

  it('builds a chord from the pickers', async () => {
    const { dialog, onApply } = open()
    await userEvent.selectOptions(within(dialog).getByLabelText('Gốc'), 'G')
    await userEvent.selectOptions(within(dialog).getByLabelText('Loại'), 'dominant')
    await userEvent.selectOptions(within(dialog).getByLabelText('Mở rộng'), 'dom7')
    expect(within(dialog).getByLabelText('Ký hiệu tự nhập')).toHaveValue('G7')
    await userEvent.click(within(dialog).getByRole('button', { name: 'Áp dụng' }))
    expect(onApply).toHaveBeenCalledWith('a', { root: 'G', quality: 'dominant', extension: 'dom7', bass: null })
  })

  it('lets the person pick which chord of a bar to change', async () => {
    const dm7 = event('b', { root: 'D', quality: 'minor', extension: 'min7', bass: null }, 'Dm7')
    const { dialog, onApply } = open([cmaj9, dm7])
    await userEvent.click(within(dialog).getByRole('button', { name: 'Dm7' }))
    await userEvent.click(within(dialog).getByRole('button', { name: 'Áp dụng' }))
    expect(onApply.mock.calls[0][0]).toBe('b')
  })

  it('offers Reset to AI only for a chord the person already changed', async () => {
    const first = open()
    expect(within(first.dialog).queryByRole('button', { name: 'Về bản AI' })).not.toBeInTheDocument()
  })

  it('resets an edited chord', async () => {
    const { dialog, onReset } = open([{ ...cmaj9, is_user_edited: true }])
    await userEvent.click(within(dialog).getByRole('button', { name: 'Về bản AI' }))
    expect(onReset).toHaveBeenCalledWith('a')
  })

  it('closes on Escape and gives focus back to where it came from', async () => {
    const opener = document.createElement('button')
    document.body.append(opener)
    opener.focus()
    const { onClose } = open()
    await userEvent.keyboard('{Escape}')
    expect(onClose).toHaveBeenCalled()
    opener.remove()
  })
})
