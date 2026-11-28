// Build-time data. Both files are produced by `python -m catanbot.export_web`.
import summaryJson from "@/data/summary.json";
import replayIndexJson from "@/public/data/replays/index.json";

import type { ReplayMeta, Summary } from "./types";

export const SUMMARY = summaryJson as unknown as Summary;
export const REPLAYS = replayIndexJson as unknown as ReplayMeta[];

export const FEATURED: ReplayMeta | undefined = REPLAYS.find((r) => r.featured) ?? REPLAYS[0];

/** Best (highest win-rate) strategy bots in the main tournament, excluding baselines. */
export function strategyRows() {
  return SUMMARY.tournament.bots.filter((b) => b.bot !== "random" && b.bot !== "greedy");
}

/** The improvement steps, without the side experiments (ablations). */
export function mainSteps() {
  return (SUMMARY.improvements?.steps ?? []).filter((st) => !st.ablation);
}

/** The published agent's step: the one the final evaluation played, else the best main step. */
export function finalStep() {
  const steps = mainSteps();
  const ev = SUMMARY.evaluation?.[0];
  const played = ev?.checkpoint
    ? steps.find((st) => st.checkpoint === ev.checkpoint && (st.lookahead?.searched_frac != null) === !!ev.lookahead)
    : undefined;
  return played ?? [...steps].sort((a, b) => b.win_rate - a.win_rate)[0];
}
