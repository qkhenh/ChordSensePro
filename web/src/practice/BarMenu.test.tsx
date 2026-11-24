import { fireEvent, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { createRef, useState } from 'react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { AnalysisMetadata, RhythmEdits, SongSection } from '../api/types'
import { gridFor } from '../grid/grid'
import { I18nProvider } from '../i18n/I18nProvider'
import { BarMenu } from './BarMenu'
import { SmartGrid } from './SmartGrid'

const EMPTY: RhythmEdits = { meter: null, tempo_scale: 1, shift_beats: 0, meter_changes: [], manual_grid: null, sections: null }
const beats = Array.from({ length: 16 }, (_, i) => i * 500)
const sections: SongSection[] = [
  { start_ms: 0, end_ms: 4000, label: 'verse', number: 1, confidence: null },
  { start_ms: 4000, end_ms: 8000, label: 'chorus', number: null, confidence: null },
]
const meta: AnalysisMetadata = {
  duration_ms: 8000,
  key: { tonic: 'C', mode: 'major', confidence: 0.9 },
  beat_grid: {
    tempo_bpm: 120,
    tempo_confidence: 0.9,
    time_signature: { numerator: 4, denominator: 4 },
    beats_per_bar: 4,
    first_beat_offset_ms: 0,
    downbeats_ms: null,
  },
  model_version: 'm',
  pipeline_version: 'p',
  structure: 'unavailable',
  rhythm: {
    status: 'detected',
    beats_ms: beats,
    downbeat_activation: beats.map(() => 0.5),
    downbeats_ms: [0, 2000, 4000, 6000],
    segments: [{ start_bar: 0, time_signature: { numerator: 4, denominator: 4 }, beats_per_bar: 4, tempo_bpm: 120, accents: [0] }],
    meter_confidence: 0.9,
    alternative: null,
    detector: 'test',
  },
  sections,
}
const chordInBar2 = {
  event_id: 'b2',
  start_ms: 2000,
  end_ms: 4000,
  chord: { root: 'F', quality: 'major', extension: 'none', bass: null },
  symbol: 'F',
  confidence: null,
  is_user_edited: false,
} as const
const grid = gridFor(meta, [chordInBar2])

const rhythm = { update: vi.fn<(change: (e: RhythmEdits) => RhythmEdits) => void>(), reset: vi.fn() }
const onEditChord = vi.fn()

function Harness() {
  const [menu, setMenu] = useState<{ bar: number; at: { x: number; y: number } } | null>(null)
  return (
    <I18nProvider>
      <SmartGrid grid={grid} mode="precise" onSeek={() => {}} rootRef={createRef()} onMenu={(bar, at) => setMenu({ bar, at })} />
      {menu && (
        <BarMenu
          grid={grid}
          bar={menu.bar}
          at={menu.at}
          sections={sections}
          durationMs={meta.duration_ms}
          rhythm={rhythm}
          onEditChord={onEditChord}
          onClose={() => setMenu(null)}
        />
      )}
    </I18nProvider>
  )
}

const cell = (n: number) => screen.getByRole('button', { name: new RegExp(`^Ô nhịp ${n}(:|$)`) })
const name = (n: number) => new RegExp(`^Ô nhịp ${n}$`)
const item = (name: string | RegExp) => screen.getByRole('menuitem', { name })
const changeOf = (call = 0) => rhythm.update.mock.calls[call][0]

beforeEach(() => {
  rhythm.update.mockClear()
  rhythm.reset.mockClear()
  onEditChord.mockClear()
})

describe('opening the menu', () => {
  it('double-click and context-menu key open the menu', async () => {
    render(<Harness />)
    fireEvent.doubleClick(cell(2))
    const menu = screen.getByRole('menu', { name: name(2) })
    expect(within(menu).getAllByRole('menuitem')[0]).toHaveFocus()
    await userEvent.keyboard('{Escape}')
    expect(screen.queryByRole('menu')).not.toBeInTheDocument()
    expect(cell(2)).toHaveFocus()

    cell(3).focus()
    fireEvent.keyDown(cell(3), { key: 'ContextMenu' })
    expect(screen.getByRole('menu', { name: name(3) })).toBeInTheDocument()
  })

  it('opens on right-click, without the browser menu', () => {
    render(<Harness />)
    const event = fireEvent.contextMenu(cell(1))
    expect(event).toBe(false) // default prevented
    expect(screen.getByRole('menu', { name: name(1) })).toBeInTheDocument()
  })

  it('opens with Shift+F10 too', () => {
    render(<Harness />)
    cell(4).focus()
    fireEvent.keyDown(cell(4), { key: 'F10', shiftKey: true })
    expect(screen.getByRole('menu', { name: name(4) })).toBeInTheDocument()
  })

  it('is worked with the arrow keys', async () => {
    render(<Harness />)
    fireEvent.doubleClick(cell(2))
    const items = within(screen.getByRole('menu')).getAllByRole('menuitem').filter((i) => !i.hasAttribute('disabled'))
    await userEvent.keyboard('{ArrowDown}')
    expect(items[1]).toHaveFocus()
    await userEvent.keyboard('{ArrowUp}{ArrowUp}')
    expect(items[items.length - 1]).toHaveFocus() // wraps around
    await userEvent.keyboard('{Home}')
    expect(items[0]).toHaveFocus()
  })
})

describe('what it does', () => {
  it('edit chord opens the existing modal', async () => {
    render(<Harness />)
    fireEvent.doubleClick(cell(2))
    await userEvent.click(item('Sửa hợp âm…'))
    expect(onEditChord).toHaveBeenCalledWith(1)
    expect(screen.queryByRole('menu')).not.toBeInTheDocument()
  })

  it('shift earlier saves shift -1, later +1', async () => {
    render(<Harness />)
    fireEvent.doubleClick(cell(2))
    await userEvent.click(item('Phách 1 sớm hơn một phách'))
    expect(changeOf(0)(EMPTY).shift_beats).toBe(-1)
    fireEvent.doubleClick(cell(2))
    await userEvent.click(item('Phách 1 muộn hơn một phách'))
    expect(changeOf(1)(EMPTY).shift_beats).toBe(1)
  })

  it('bar with three beats adds two meter changes', async () => {
    render(<Harness />)
    fireEvent.doubleClick(cell(2))
    await userEvent.click(item('Ô này có N phách…'))
    const count = screen.getByRole('spinbutton', { name: 'Số phách của ô này' })
    expect(count).toHaveValue(4)
    await userEvent.clear(count)
    await userEvent.type(count, '3')
    await userEvent.click(screen.getByRole('button', { name: 'Áp dụng' }))
    expect(changeOf()(EMPTY).meter_changes).toEqual([
      { at_ms: 2000, time_signature: { numerator: 3, denominator: 4 }, beats_per_bar: 3 },
      { at_ms: 3500, time_signature: { numerator: 4, denominator: 4 }, beats_per_bar: 4 },
    ])
    expect(screen.queryByRole('menu')).not.toBeInTheDocument()
  })

  it('changes the meter from a bar on', async () => {
    render(<Harness />)
    fireEvent.doubleClick(cell(3))
    await userEvent.click(item('Đổi nhịp từ ô này…'))
    await userEvent.selectOptions(screen.getByRole('combobox', { name: 'Loại nhịp' }), '3/4')
    await userEvent.click(screen.getByRole('button', { name: 'Áp dụng' }))
    expect(changeOf()(EMPTY).meter_changes).toEqual([{ at_ms: 4000, time_signature: { numerator: 3, denominator: 4 }, beats_per_bar: 3 }])
  })

  it('new section here splits the section at the bar', async () => {
    render(<Harness />)
    fireEvent.doubleClick(cell(2))
    await userEvent.click(item('Bắt đầu phần mới ở đây…'))
    await userEvent.selectOptions(screen.getByRole('combobox', { name: 'Tên phần' }), 'bridge')
    await userEvent.type(screen.getByRole('spinbutton', { name: 'Số thứ tự (không bắt buộc)' }), '2')
    await userEvent.click(screen.getByRole('button', { name: 'Áp dụng' }))
    expect(changeOf()(EMPTY).sections).toEqual([
      { start_ms: 0, end_ms: 2000, label: 'verse', number: 1, confidence: null },
      { start_ms: 2000, end_ms: 4000, label: 'bridge', number: 2, confidence: null },
      { start_ms: 4000, end_ms: 8000, label: 'chorus', number: null, confidence: null },
    ])
  })

  it('edits or removes a section only on the bar it starts on', async () => {
    render(<Harness />)
    fireEvent.doubleClick(cell(2))
    expect(item('Sửa phần…')).toBeDisabled()
    expect(item('Xoá phần')).toBeDisabled()
    await userEvent.keyboard('{Escape}')
    fireEvent.doubleClick(cell(3))
    await userEvent.click(item('Xoá phần'))
    expect(changeOf()(EMPTY).sections).toEqual([{ start_ms: 0, end_ms: 8000, label: 'verse', number: 1, confidence: null }])
  })

  it('renames a section', async () => {
    render(<Harness />)
    fireEvent.doubleClick(cell(3))
    await userEvent.click(item('Sửa phần…'))
    expect(screen.getByRole('combobox', { name: 'Tên phần' })).toHaveValue('chorus')
    await userEvent.selectOptions(screen.getByRole('combobox', { name: 'Tên phần' }), 'outro')
    await userEvent.click(screen.getByRole('button', { name: 'Áp dụng' }))
    expect(changeOf()(EMPTY).sections?.[1]).toMatchObject({ start_ms: 4000, label: 'outro' })
  })

  it('reset rhythm clears the layer', async () => {
    render(<Harness />)
    fireEvent.doubleClick(cell(1))
    await userEvent.click(item('Về bản của AI (nhịp)'))
    expect(rhythm.reset).toHaveBeenCalledTimes(1)
  })

  it('a form can be cancelled without saving anything', async () => {
    render(<Harness />)
    fireEvent.doubleClick(cell(2))
    await userEvent.click(item('Ô này có N phách…'))
    await userEvent.click(screen.getByRole('button', { name: 'Huỷ' }))
    expect(rhythm.update).not.toHaveBeenCalled()
    expect(screen.queryByRole('menu')).not.toBeInTheDocument()
  })
})
