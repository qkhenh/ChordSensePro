import type { ChordStyle } from '../format/chord'
import { useI18n } from '../i18n/context'
import type { HarmonyView } from './useHarmonyView'

const STYLES: readonly ChordStyle[] = ['pop', 'jazz']
const BUTTON =
  'rounded-md border border-white/10 px-2 py-1 text-sm text-slate-200 hover:bg-white/10 aria-pressed:border-brand-purple-light aria-pressed:bg-brand-purple/40'

export function HarmonyToggle({ view }: { view: HarmonyView }) {
  const { t } = useI18n()
  return (
    <div className="flex flex-wrap items-center gap-3">
      <div role="group" aria-label={t.practice.chordStyle} className="flex items-center gap-1">
        {STYLES.map((s) => (
          <button key={s} type="button" aria-pressed={s === view.style} onClick={() => view.setStyle(s)} className={BUTTON}>
            {t.practice[s]}
          </button>
        ))}
      </div>
      <button type="button" aria-pressed={view.showHarmony} onClick={() => view.setShowHarmony(!view.showHarmony)} className={BUTTON}>
        {t.practice.harmony}
      </button>
    </div>
  )
}
