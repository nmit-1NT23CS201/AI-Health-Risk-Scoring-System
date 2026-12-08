/** Hale brand mark: an "H" whose crossbar is a pulse trace. Same artwork as app/icon.svg. */
export default function HaleMark({ size = 32, className }: { size?: number; className?: string }) {
  return (
    <svg width={size} height={size} viewBox="0 0 64 64" fill="none" className={className} aria-hidden focusable="false">
      <rect x="2" y="2" width="60" height="60" rx="16" fill="var(--hale-mark-bg, #0B63B6)" />
      <path d="M19 15V49M45 15V49" stroke="var(--hale-mark-fg, #fff)" strokeWidth="5" strokeLinecap="round" />
      <path
        d="M19 32H25.5L29 25L34 40L37.5 32H45"
        stroke="var(--hale-mark-fg, #fff)"
        strokeWidth="4.5"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}
