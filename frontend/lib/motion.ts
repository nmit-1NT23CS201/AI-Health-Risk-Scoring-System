import type { Transition, Variants } from "framer-motion";

/** Smooth deceleration curve for panel reveals, gauges, and diverging bars. */
export const EASE_OUT_EXPO = [0.16, 1, 0.3, 1] as const;

/** Snappy spring for segmented pills, tab underlines, and active sidebar indicators. */
export const SPRING_SNAPPY: Transition = { type: "spring", stiffness: 420, damping: 32, mass: 0.8 };

/** Gentle spring for expandable drawers, cards, and modal entrances. */
export const SPRING_GENTLE: Transition = { type: "spring", stiffness: 260, damping: 28 };

/** Backward-compatible aliases for existing components. */
export const SPRING: Transition = SPRING_GENTLE;

/** Height/opacity flow for drawers and collapsible sections. */
export const FLOW: Transition = { duration: 0.24, ease: EASE_OUT_EXPO };

/** Subtle tactile press feedback for buttons and interactive tiles. */
export const TAP = { scale: 0.985 };

/** Staggered list/grid choreography (40ms cadence). */
export const STAGGER_CONTAINER: Variants = {
  hidden: { opacity: 0 },
  show: {
    opacity: 1,
    transition: { staggerChildren: 0.045, delayChildren: 0.02 },
  },
};

export const STAGGER_ITEM: Variants = {
  hidden: { opacity: 0, y: 10 },
  show: {
    opacity: 1,
    y: 0,
    transition: { duration: 0.24, ease: EASE_OUT_EXPO },
  },
};
