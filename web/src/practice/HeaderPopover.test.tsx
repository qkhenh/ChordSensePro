import { fireEvent, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { Settings2 } from 'lucide-react'
import { useState } from 'react'
import { describe, expect, it } from 'vitest'
import { HeaderPopover } from './HeaderPopover'

function Two() {
  const [open, setOpen] = useState<'a' | 'b' | null>(null)
  return (
    <>
      <HeaderPopover icon={<Settings2 />} label="Cài đặt A" open={open === 'a'} onOpenChange={(o) => setOpen(o ? 'a' : null)}>
        <button type="button">inside A</button>
      </HeaderPopover>
      <HeaderPopover icon={<Settings2 />} label="Cài đặt B" open={open === 'b'} onOpenChange={(o) => setOpen(o ? 'b' : null)}>
        <button type="button">inside B</button>
      </HeaderPopover>
      <button type="button">outside</button>
    </>
  )
}

describe('HeaderPopover', () => {
  it('is an icon button with a label that opens a small dialog', async () => {
    render(<Two />)
    const button = screen.getByRole('button', { name: 'Cài đặt A' })
    expect(button).toHaveAttribute('aria-haspopup', 'dialog')
    expect(button).toHaveAttribute('aria-expanded', 'false')
    expect(button).toHaveAttribute('title', 'Cài đặt A')
    await userEvent.click(button)
    expect(screen.getByRole('dialog', { name: 'Cài đặt A' })).toBeInTheDocument()
    expect(button).toHaveAttribute('aria-expanded', 'true')
  })

  it('popovers: one at a time, Esc closes and refocuses the icon', async () => {
    render(<Two />)
    await userEvent.click(screen.getByRole('button', { name: 'Cài đặt A' }))
    await userEvent.click(screen.getByRole('button', { name: 'Cài đặt B' }))
    expect(screen.queryByRole('dialog', { name: 'Cài đặt A' })).not.toBeInTheDocument()
    expect(screen.getByRole('dialog', { name: 'Cài đặt B' })).toBeInTheDocument()
    screen.getByRole('button', { name: 'inside B' }).focus()
    await userEvent.keyboard('{Escape}')
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Cài đặt B' })).toHaveFocus()
  })

  it('Esc closes it right after opening, while focus is still on the icon', async () => {
    render(<Two />)
    await userEvent.click(screen.getByRole('button', { name: 'Cài đặt A' }))
    expect(screen.getByRole('button', { name: 'Cài đặt A' })).toHaveFocus()
    await userEvent.keyboard('{Escape}')
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
  })

  it('opens from the keyboard', async () => {
    render(<Two />)
    screen.getByRole('button', { name: 'Cài đặt A' }).focus()
    await userEvent.keyboard('{Enter}')
    expect(screen.getByRole('dialog', { name: 'Cài đặt A' })).toBeInTheDocument()
  })

  it('a click outside closes it', async () => {
    render(<Two />)
    await userEvent.click(screen.getByRole('button', { name: 'Cài đặt A' }))
    fireEvent.pointerDown(screen.getByRole('button', { name: 'outside' }))
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
  })

  it('a click inside keeps it open', async () => {
    render(<Two />)
    await userEvent.click(screen.getByRole('button', { name: 'Cài đặt A' }))
    await userEvent.click(screen.getByRole('button', { name: 'inside A' }))
    expect(screen.getByRole('dialog', { name: 'Cài đặt A' })).toBeInTheDocument()
  })
})
